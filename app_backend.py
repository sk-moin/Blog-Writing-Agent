from __future__ import annotations

import json
import operator
import os
import re
import time
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send, interrupt
from langgraph.checkpoint.memory import MemorySaver

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

import requests

load_dotenv()

# ============================================================
# 1) SCHEMAS
# ============================================================
class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence goal for this section.")
    bullets: List[str] = Field(..., min_length=3, max_length=6)
    target_words: int = Field(..., description="Target words (120–550).")
    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    queries: List[str] = Field(default_factory=list)


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)


class ImageSpec(BaseModel):
    placeholder: str
    filename: str
    alt: str
    caption: str
    prompt: str
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"


class GlobalImagePlan(BaseModel):
    md_with_placeholders: str
    images: List[ImageSpec] = Field(default_factory=list)


# ============================================================
# 2) STATE  — added: approval_decision, publish_targets, publish_results
# ============================================================
class State(TypedDict):
    topic: str
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]
    as_of: str
    recency_days: int
    sections: Annotated[List[tuple[int, str]], operator.add]
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]
    final: str

    # ── NEW: human-in-the-loop ──
    approval_decision: str          # "approve" | "reject" | "edit"
    edited_content: str             # filled when human edits before publish

    # ── NEW: publishing ──
    publish_targets: List[str]      # e.g. ["linkedin", "x", "devto"]
    publish_results: dict           # {platform: {"ok": bool, "url": str, "error": str}}


# ============================================================
# 3) LLM  +  parse_json (works on every model/provider)
# ============================================================
FREE_MODELS = [
    "meta-llama/llama-3.3-70b-instruct:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "openai/gpt-oss-120b:free",
    "google/gemma-3-27b-it:free",
    "qwen/qwen3-coder:free",
]


def _make_client(model: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        temperature=0,
        max_tokens=4096,
        max_retries=0,
    )


def _strip_fences(text: str) -> str:
    text = text.strip()
    m = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
    return m.group(1).strip() if m else text


def _llm_call(messages: list) -> str:
    """Raw text call with model fallback."""
    import openai
    last_err = None
    for model_id in FREE_MODELS:
        client = _make_client(model_id)
        for attempt in range(2):
            try:
                resp = client.invoke(messages).content
                if not resp or not resp.strip():
                    raise ValueError("Empty response from model")
                return resp.strip()
        
            except openai.NotFoundError as e:
                last_err = e
                break
            except openai.RateLimitError as e:
                wait = 5 * (2 ** attempt)
                print(f"  [RateLimit] {model_id} waiting {wait}s…")
                time.sleep(wait)
                last_err = e
            except Exception as e:
                last_err = e
                break
    raise ValueError(f"_llm_call exhausted all models. Last: {last_err}")


def parse_json(schema: type, messages: list, retries: int = 3):
    """
    Drop-in replacement for llm.with_structured_output(Schema).invoke().
    Works on every OpenRouter model — no beta.parse API needed.
    """
    schema_str = json.dumps(schema.model_json_schema(), indent=2)
    patched = list(messages)
    patched[-1] = HumanMessage(
        content=patched[-1].content
        + f"\n\nReply with ONLY a valid JSON object matching this schema "
          f"(no markdown, no extra text):\n{schema_str}"
    )
    last_err = None
    for attempt in range(retries):
        try:
            raw = _llm_call(patched)
            return schema.model_validate(json.loads(_strip_fences(raw)))
        except Exception as e:
            last_err = e
            print(f"  [parse_json] attempt {attempt+1}/{retries} failed: {e}")
    raise ValueError(f"parse_json failed after {retries} attempts: {last_err}")


# ============================================================
# 4) ROUTER
# ============================================================
ROUTER_SYSTEM = """You are a routing module for a technical blog planner.
Modes:
- closed_book (needs_research=false): evergreen concepts.
- hybrid (needs_research=true): needs up-to-date examples/tools.
- open_book (needs_research=true): volatile — latest/news/rankings.
If needs_research=true, output 3-10 scoped search queries.
"""


def router_node(state: State) -> dict:
    decision = parse_json(
        RouterDecision,
        [SystemMessage(content=ROUTER_SYSTEM),
         HumanMessage(content=f"Topic: {state['topic']}\nAs-of: {state['as_of']}")],
    )
    recency = 7 if decision.mode == "open_book" else (45 if decision.mode == "hybrid" else 3650)
    return {"needs_research": decision.needs_research, "mode": decision.mode,
            "queries": decision.queries, "recency_days": recency}


def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"


# ============================================================
# 5) RESEARCH
# ============================================================
def _tavily_search(query: str, max_results: int = 5) -> List[dict]:
    if not os.getenv("TAVILY_API_KEY"):
        return []
    try:
        from langchain_tavily import TavilySearch
        tool = TavilySearch(max_results=max_results)
        results = tool.invoke({"query": query})
        if isinstance(results, dict):
            results = results.get("results", [])
        out = []
        for r in results or []:
            if isinstance(r, str):
                continue
            out.append({"title": r.get("title") or "", "url": r.get("url") or "",
                        "snippet": r.get("content") or r.get("snippet") or "",
                        "published_at": r.get("published_date") or r.get("published_at"),
                        "source": r.get("source")})
        return out
    except Exception:
        return []


RESEARCH_SYSTEM = """You are a research synthesizer. Given raw web search results,
produce deduplicated EvidenceItem objects. Only include items with a non-empty url.
Normalize published_at to YYYY-MM-DD if reliable; else null. Deduplicate by URL."""


def research_node(state: State) -> dict:
    queries = (state.get("queries") or [])[:8]
    raw: List[dict] = []
    for q in queries:
        raw.extend(_tavily_search(q, max_results=5))
    if not raw:
        return {"evidence": []}
    pack = parse_json(EvidencePack,
                      [SystemMessage(content=RESEARCH_SYSTEM),
                       HumanMessage(content=f"Raw results:\n{raw[:15]}")])
    dedup = {e.url: e for e in pack.evidence if e.url}
    return {"evidence": list(dedup.values())}


# ============================================================
# 6) ORCHESTRATOR
# ============================================================
ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Produce a highly actionable outline for a technical blog post.
Requirements: 5-9 tasks, each with goal + 3-6 bullets + target_words (120-550).
closed_book: evergreen. hybrid: use evidence, mark requires_citations=true.
open_book: blog_kind=news_roundup, events+implications only."""


def orchestrator_node(state: State) -> dict:
    evidence = state.get("evidence", [])
    mode = state.get("mode", "closed_book")
    plan = parse_json(
        Plan,
        [SystemMessage(content=ORCH_SYSTEM),
         HumanMessage(content=(f"Topic: {state['topic']}\nMode: {mode}\n"
                               f"Evidence:\n{[e.model_dump() for e in evidence][:12]}"))]
    )
    if mode == "open_book":
        plan.blog_kind = "news_roundup"
    return {"plan": plan}


# ============================================================
# 7) FANOUT + WORKER
# ============================================================
def fanout(state: State):
    return [Send("worker", {"task": task.model_dump(), "topic": state["topic"],
                            "mode": state["mode"], "as_of": state["as_of"],
                            "plan": state["plan"].model_dump(),
                            "evidence": [e.model_dump() for e in state.get("evidence", [])]})
            for task in state["plan"].tasks]


WORKER_SYSTEM = """You are a senior technical writer. Write ONE blog section in Markdown.
- Cover ALL bullets in order. Target words ±15%.
- Start with '## <Section Title>'. Output section markdown only.
- news_roundup: events+implications only, no tutorials.
- open_book/requires_citations: cite evidence URLs as ([Source](URL)).
- requires_code: include a minimal correct code snippet."""


def worker_node(payload: dict) -> dict:
    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]
    bullets_text = "\n- " + "\n- ".join(task.bullets)
    evidence_text = "\n".join(f"- {e.title} | {e.url}" for e in evidence[:20])

    section_md = _llm_call([
        SystemMessage(content=WORKER_SYSTEM),
        HumanMessage(content=(
            f"Blog title: {plan.blog_title}\nAudience: {plan.audience}\n"
            f"Tone: {plan.tone}\nBlog kind: {plan.blog_kind}\n"
            f"Topic: {payload['topic']}\nMode: {payload.get('mode')}\n\n"
            f"Section: {task.title}\nGoal: {task.goal}\n"
            f"Target words: {task.target_words}\n"
            f"requires_code: {task.requires_code}\nrequires_citations: {task.requires_citations}\n"
            f"Bullets:{bullets_text}\n\nEvidence:\n{evidence_text}\n"
        ))
    ])
    return {"sections": [(task.id, section_md)]}


# ============================================================
# 8) REDUCER SUBGRAPH (merge → images → save)
# ============================================================
def _safe_slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9 _-]+", "", title.strip().lower())
    return re.sub(r"\s+", "_", s).strip("_") or "blog"


def merge_content(state: State) -> dict:
    plan = state["plan"]
    ordered = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    return {"merged_md": f"# {plan.blog_title}\n\n" + "\n\n".join(ordered) + "\n"}


DECIDE_IMAGES_SYSTEM = """You are a technical editor. Decide if images are needed (max 3).
Each image must materially improve understanding. Use placeholders [[IMAGE_1]] etc.
If no images needed: md_with_placeholders equals input and images=[].
Return strictly GlobalImagePlan JSON."""


def decide_images(state: State) -> dict:
    plan = state["plan"]
    assert plan is not None
    try:
        image_plan = parse_json(
            GlobalImagePlan,
            [SystemMessage(content=DECIDE_IMAGES_SYSTEM),
             HumanMessage(content=(
                 f"Blog kind: {plan.blog_kind}\nTopic: {state['topic']}\n\n"
                 f"{state['merged_md']}"
             ))]
        )
        return {
            "md_with_placeholders": image_plan.md_with_placeholders,
            "image_specs": [img.model_dump() for img in image_plan.images],
        }
    except Exception as e:
        # Graceful fallback: skip images, pass markdown through unchanged
        print(f"[decide_images] Skipping image generation due to error: {e}")
        return {
            "md_with_placeholders": state["merged_md"],
            "image_specs": [],
        }


def _gemini_image(prompt: str) -> bytes:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    resp = client.models.generate_content(
        model="gemini-2.5-flash-image", contents=prompt,
        config=types.GenerateContentConfig(response_modalities=["IMAGE"]))
    parts = getattr(resp, "parts", None) or (
        resp.candidates[0].content.parts if getattr(resp, "candidates", None) else None)
    if not parts:
        raise RuntimeError("No image returned.")
    for part in parts:
        inline = getattr(part, "inline_data", None)
        if inline and getattr(inline, "data", None):
            return inline.data
    raise RuntimeError("No inline bytes.")


def generate_and_place_images(state: State) -> dict:
    plan = state["plan"]
    md = state.get("md_with_placeholders") or state["merged_md"]
    specs = state.get("image_specs") or []

    if not specs:
        Path(f"{_safe_slug(plan.blog_title)}.md").write_text(md, encoding="utf-8")
        return {"final": md}

    Path("images").mkdir(exist_ok=True)
    for spec in specs:
        out_path = Path("images") / spec["filename"]
        if not out_path.exists():
            try:
                out_path.write_bytes(_gemini_image(spec["prompt"]))
            except Exception as e:
                md = md.replace(spec["placeholder"],
                                f"> **[IMAGE FAILED]** {spec.get('caption','')}\n> Error: {e}\n")
                continue
        md = md.replace(spec["placeholder"],
                        f"![{spec['alt']}](images/{spec['filename']})\n*{spec['caption']}*")

    Path(f"{_safe_slug(plan.blog_title)}.md").write_text(md, encoding="utf-8")
    return {"final": md}


reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node("generate_and_place_images", generate_and_place_images)
reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)
reducer_subgraph = reducer_graph.compile()


# ============================================================
# 9) HUMAN-IN-THE-LOOP  — pauses graph, waits for approval
# ============================================================
def human_review_node(state: State) -> dict:
    """
    Pauses execution via LangGraph interrupt().
    The Streamlit UI resumes the graph by calling:
        app.invoke(Command(resume=decision), config=thread_config)
    where decision = {"decision": "approve"|"reject", "edited_content": "..."}
    """
    decision_payload = interrupt({
        "blog_title": state["plan"].blog_title if state["plan"] else "",
        "final_md": state["final"],
        "message": "Review the blog. Approve, reject, or edit before publishing.",
    })

    # decision_payload arrives when the graph is resumed
    decision = decision_payload.get("decision", "approve")
    edited  = decision_payload.get("edited_content", "")

    updates: dict = {"approval_decision": decision}
    if edited:
        updates["edited_content"] = edited
        updates["final"] = edited          # replace final with edited version
    return updates


def route_after_review(state: State) -> str:
    if state.get("approval_decision") == "reject":
        return END
    return "publisher"


# ============================================================
# 10) PUBLISHERS  —  LinkedIn, X (Twitter), Dev.to
# ============================================================

def _publish_linkedin(content: str, title: str) -> dict:
    """
    Posts a text article update to LinkedIn.
    Required env vars:
      LINKEDIN_ACCESS_TOKEN  — OAuth2 bearer token
      LINKEDIN_PERSON_URN    — urn:li:person:<id>  (from /v2/me)
    """
    token = os.getenv("LINKEDIN_ACCESS_TOKEN")
    urn   = os.getenv("LINKEDIN_PERSON_URN")
    if not token or not urn:
        return {"ok": False, "error": "Missing LINKEDIN_ACCESS_TOKEN or LINKEDIN_PERSON_URN"}

    # LinkedIn allows max ~3000 chars in a post; truncate gracefully
    snippet = content[:2800] + ("\n\n…[read more]" if len(content) > 2800 else "")

    payload = {
        "author": urn,
        "lifecycleState": "PUBLISHED",
        "specificContent": {
            "com.linkedin.ugc.ShareContent": {
                "shareCommentary": {"text": snippet},
                "shareMediaCategory": "NONE",
            }
        },
        "visibility": {"com.linkedin.ugc.MemberNetworkVisibility": "PUBLIC"},
    }
    r = requests.post(
        "https://api.linkedin.com/v2/ugcPosts",
        headers={"Authorization": f"Bearer {token}",
                 "Content-Type": "application/json",
                 "X-Restli-Protocol-Version": "2.0.0"},
        json=payload,
        timeout=30,
    )
    if r.status_code in (200, 201):
        post_id = r.headers.get("x-restli-id", "")
        return {"ok": True, "url": f"https://www.linkedin.com/feed/update/{post_id}/"}
    return {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:300]}"}


def _publish_x(content: str, title: str) -> dict:
    """
    Posts a tweet thread to X (Twitter) via v2 API.
    Required env vars:
      X_BEARER_TOKEN        — App-only bearer OR OAuth1 token
      X_API_KEY, X_API_SECRET, X_ACCESS_TOKEN, X_ACCESS_SECRET
    Note: tweeting requires OAuth1 user context (not just bearer).
    pip install tweepy
    """
    try:
        import tweepy
    except ImportError:
        return {"ok": False, "error": "tweepy not installed. Run: pip install tweepy"}

    api_key    = os.getenv("X_API_KEY")
    api_secret = os.getenv("X_API_SECRET")
    acc_token  = os.getenv("X_ACCESS_TOKEN")
    acc_secret = os.getenv("X_ACCESS_SECRET")

    if not all([api_key, api_secret, acc_token, acc_secret]):
        return {"ok": False, "error": "Missing X_API_KEY / X_API_SECRET / X_ACCESS_TOKEN / X_ACCESS_SECRET"}

    client = tweepy.Client(
        consumer_key=api_key, consumer_secret=api_secret,
        access_token=acc_token, access_token_secret=acc_secret,
    )

    # Build a short hook tweet + link to the saved .md (or just the hook)
    hook = f"📝 {title}\n\n" + content[:220] + "…"
    resp = client.create_tweet(text=hook)
    if resp.data:
        tweet_id = resp.data["id"]
        return {"ok": True, "url": f"https://twitter.com/i/web/status/{tweet_id}"}
    return {"ok": False, "error": str(resp)}


def _publish_devto(content: str, title: str) -> dict:
    """
    Publishes to Dev.to as a draft (published=False) or live post.
    Required env var:  DEVTO_API_KEY
    Set DEVTO_PUBLISH=true to publish immediately (default: draft).
    """
    api_key = os.getenv("DEVTO_API_KEY")
    if not api_key:
        return {"ok": False, "error": "Missing DEVTO_API_KEY"}

    published = os.getenv("DEVTO_PUBLISH", "false").lower() == "true"
    payload = {
        "article": {
            "title": title,
            "body_markdown": content,
            "published": published,
            "tags": ["ai", "machinelearning", "writing"],
        }
    }
    r = requests.post(
        "https://dev.to/api/articles",
        headers={"api-key": api_key, "Content-Type": "application/json"},
        json=payload,
        timeout=30,
    )
    if r.status_code in (200, 201):
        data = r.json()
        return {"ok": True, "url": data.get("url", "https://dev.to")}
    return {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:300]}"}


def _publish_hashnode(content: str, title: str) -> dict:
    """
    Publishes to Hashnode via GraphQL API.
    Required env vars:
      HASHNODE_TOKEN          — Personal Access Token
      HASHNODE_PUBLICATION_ID — Your publication ID (from dashboard URL)
    """
    token  = os.getenv("HASHNODE_TOKEN")
    pub_id = os.getenv("HASHNODE_PUBLICATION_ID")
    if not token or not pub_id:
        return {"ok": False, "error": "Missing HASHNODE_TOKEN or HASHNODE_PUBLICATION_ID"}

    query = """
    mutation PublishPost($input: PublishPostInput!) {
      publishPost(input: $input) {
        post { url }
      }
    }
    """
    variables = {
        "input": {
            "title": title,
            "contentMarkdown": content,
            "publicationId": pub_id,
            "tags": [],
        }
    }
    r = requests.post(
        "https://gql.hashnode.com",
        headers={"Authorization": token, "Content-Type": "application/json"},
        json={"query": query, "variables": variables},
        timeout=30,
    )
    data = r.json()
    if "errors" in data:
        return {"ok": False, "error": str(data["errors"][:1])}
    url = data.get("data", {}).get("publishPost", {}).get("post", {}).get("url", "")
    return {"ok": True, "url": url}


PUBLISHERS = {
    "linkedin": _publish_linkedin,
    "x":        _publish_x,
    "devto":    _publish_devto,
    "hashnode": _publish_hashnode,
}


def publisher_node(state: State) -> dict:
    """
    Calls each requested publisher and collects results.
    Uses edited_content if human made edits, otherwise final.
    """
    content = state.get("edited_content") or state.get("final") or ""
    title   = state["plan"].blog_title if state["plan"] else "Blog Post"
    targets = state.get("publish_targets") or []

    results = {}
    for platform in targets:
        fn = PUBLISHERS.get(platform.lower())
        if fn is None:
            results[platform] = {"ok": False, "error": f"Unknown platform '{platform}'"}
        else:
            try:
                results[platform] = fn(content, title)
            except Exception as e:
                results[platform] = {"ok": False, "error": str(e)}

    return {"publish_results": results}


# ============================================================
# 11) BUILD MAIN GRAPH  (with checkpointer for interrupt support)
# ============================================================
checkpointer = MemorySaver()

g = StateGraph(State)
g.add_node("router",       router_node)
g.add_node("research",     research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker",       worker_node)
g.add_node("reducer",      reducer_subgraph)
g.add_node("human_review", human_review_node)   # ← NEW
g.add_node("publisher",    publisher_node)       # ← NEW

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")
g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", "human_review")            # ← pauses here
g.add_conditional_edges("human_review", route_after_review, {"publisher": "publisher", END: END})
g.add_edge("publisher", END)

# IMPORTANT: checkpointer is required for interrupt() to work
app = g.compile(checkpointer=checkpointer)


# ============================================================
# 12) RUNNER HELPERS
# ============================================================
def make_inputs(topic: str, publish_targets: List[str] = None, as_of: str = None) -> dict:
    return {
        "topic": topic,
        "mode": "closed_book",
        "needs_research": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "as_of": as_of or date.today().isoformat(),
        "recency_days": 7,
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "final": "",
        "approval_decision": "",
        "edited_content": "",
        "publish_targets": publish_targets or [],
        "publish_results": {},
    }


def run(topic: str, publish_targets: List[str] = None, thread_id: str = "default") -> dict:
    """
    Non-interactive run (auto-approves). Useful for notebooks.
    For interactive approval, use the Streamlit app.
    """
    from langgraph.types import Command

    config = {"configurable": {"thread_id": thread_id}}
    inputs = make_inputs(topic, publish_targets)

    # First pass — runs until interrupt at human_review
    result = app.invoke(inputs, config=config)

    # Auto-approve and resume
    result = app.invoke(
        Command(resume={"decision": "approve", "edited_content": ""}),
        config=config,
    )
    return result