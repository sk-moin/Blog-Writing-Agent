from __future__ import annotations

import json
import os
import re
import uuid
import zipfile
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Iterator

import pandas as pd
import streamlit as st
from langgraph.types import Command

from app_backend import app, make_inputs

# ============================================================
# HELPERS
# ============================================================
def safe_slug(title: str) -> str:
    s = re.sub(r"[^a-z0-9 _-]+", "", title.strip().lower())
    return re.sub(r"\s+", "_", s).strip("_") or "blog"


def bundle_zip(md_text: str, md_filename: str, images_dir: Path) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(md_filename, md_text.encode("utf-8"))
        if images_dir.exists():
            for p in images_dir.rglob("*"):
                if p.is_file():
                    z.write(p, arcname=str(p))
    return buf.getvalue()


def images_zip(images_dir: Path) -> Optional[bytes]:
    if not images_dir.exists():
        return None
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in images_dir.rglob("*"):
            if p.is_file():
                z.write(p, arcname=str(p))
    return buf.getvalue()


def list_past_blogs() -> List[Path]:
    files = [p for p in Path(".").glob("*.md") if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def extract_title_from_md(md: str, fallback: str) -> str:
    for line in md.splitlines():
        if line.startswith("# "):
            return line[2:].strip() or fallback
    return fallback


_MD_IMG_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)]+)\)")
_CAP_RE    = re.compile(r"^\*(?P<cap>.+)\*$")


def render_markdown_with_local_images(md: str):
    matches = list(_MD_IMG_RE.finditer(md))
    if not matches:
        st.markdown(md, unsafe_allow_html=False)
        return
    parts: List[Tuple[str, str]] = []
    last = 0
    for m in matches:
        if md[last:m.start()]:
            parts.append(("md", md[last:m.start()]))
        parts.append(("img", f"{m.group('alt')}|||{m.group('src')}"))
        last = m.end()
    if md[last:]:
        parts.append(("md", md[last:]))
    i = 0
    while i < len(parts):
        kind, payload = parts[i]
        if kind == "md":
            st.markdown(payload, unsafe_allow_html=False)
            i += 1
            continue
        alt, src = payload.split("|||", 1)
        caption = None
        if i + 1 < len(parts) and parts[i + 1][0] == "md":
            nxt = parts[i + 1][1].lstrip()
            first = nxt.splitlines()[0].strip() if nxt.strip() else ""
            mc = _CAP_RE.match(first)
            if mc:
                caption = mc.group("cap").strip()
                parts[i + 1] = ("md", "\n".join(nxt.splitlines()[1:]))
        if src.startswith("http"):
            st.image(src, caption=caption or alt or None, use_container_width=True)
        else:
            p = Path(src.lstrip("./ ")).resolve()
            if p.exists():
                st.image(str(p), caption=caption or alt or None, use_container_width=True)
            else:
                st.warning(f"Image not found: `{src}`")
        i += 1


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(page_title="Blog Writing Agent", layout="wide")
st.title("📝 Blog Writing Agent")

# ── Session state defaults ──
for key, default in [
    ("thread_id", str(uuid.uuid4())),
    ("phase", "idle"),          # idle | generating | awaiting_approval | done
    ("last_out", None),
    ("logs", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.header("⚙️ Generate New Blog")
    topic = st.text_area("Topic", height=100, placeholder="e.g. Self-Attention in Transformers")
    as_of = st.date_input("As-of date", value=date.today())

    st.subheader("📢 Publish to")
    pub_linkedin = st.checkbox("LinkedIn",  value=False)
    pub_x        = st.checkbox("X (Twitter)", value=False)
    pub_devto    = st.checkbox("Dev.to",    value=False)
    pub_hashnode = st.checkbox("Hashnode",  value=False)

    publish_targets = []
    if pub_linkedin: publish_targets.append("linkedin")
    if pub_x:        publish_targets.append("x")
    if pub_devto:    publish_targets.append("devto")
    if pub_hashnode: publish_targets.append("hashnode")

    run_btn = st.button("🚀 Generate Blog", type="primary",
                        disabled=(st.session_state.phase == "generating"))

    st.divider()

    # API key status indicators
    st.caption("**API Keys detected:**")
    for env, label in [("OPENROUTER_API_KEY", "OpenRouter"),
                       ("TAVILY_API_KEY", "Tavily"),
                       ("GOOGLE_API_KEY", "Google (images)"),
                       ("LINKEDIN_ACCESS_TOKEN", "LinkedIn"),
                       ("X_API_KEY", "X / Twitter"),
                       ("DEVTO_API_KEY", "Dev.to"),
                       ("HASHNODE_TOKEN", "Hashnode")]:
        icon = "✅" if os.getenv(env) else "❌"
        st.caption(f"{icon} {label}")

    st.divider()
    st.subheader("📂 Past Blogs")
    past_files = list_past_blogs()
    if not past_files:
        st.caption("No saved blogs yet.")
    else:
        options, file_by_label = [], {}
        for p in past_files[:30]:
            try:
                md_text = p.read_text(encoding="utf-8", errors="replace")
                title = extract_title_from_md(md_text, p.stem)
            except Exception:
                title = p.stem
            label = f"{title} · {p.name}"
            options.append(label)
            file_by_label[label] = p

        selected = st.radio("Select", options, index=0, label_visibility="collapsed")
        if st.button("📂 Load"):
            md_text = file_by_label[selected].read_text(encoding="utf-8", errors="replace")
            st.session_state.last_out = {"final": md_text, "plan": None,
                                          "evidence": [], "image_specs": [],
                                          "publish_results": {}}
            st.session_state.phase = "done"
            st.rerun()


# ============================================================
# TABS
# ============================================================
tab_plan, tab_evidence, tab_preview, tab_images, tab_approve, tab_publish, tab_logs = st.tabs([
    "🧩 Plan", "🔎 Evidence", "📝 Preview", "🖼️ Images",
    "✅ Review & Approve", "📢 Publish Results", "🧾 Logs",
])


def log(msg: str):
    st.session_state.logs.append(msg)


# ============================================================
# GENERATION TRIGGER
# ============================================================
if run_btn:
    if not topic.strip():
        st.warning("Please enter a topic.")
        st.stop()

    # Fresh thread for each run
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.phase = "generating"
    st.session_state.last_out = None
    st.session_state.logs = []

    inputs = make_inputs(topic.strip(), publish_targets, as_of.isoformat())
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    status = st.status("🔄 Generating blog…", expanded=True)
    current_state: Dict[str, Any] = {}

    try:
        for step in app.stream(inputs, config=config, stream_mode="updates"):
            node_name = next(iter(step), None)
            if node_name:
                status.write(f"➡️ `{node_name}`")
            current_state.update(next(iter(step.values()), {}))
            log(f"[{node_name}] {json.dumps(step, default=str)[:800]}")

    except Exception as e:
        err = str(e)
        # LangGraph raises when the graph hits an interrupt — this is normal
        if "interrupt" in err.lower() or "GraphInterrupt" in type(e).__name__:
            status.update(label="⏸️ Awaiting your approval", state="running", expanded=False)
            st.session_state.phase = "awaiting_approval"
            # Grab the latest graph state via get_state
            graph_state = app.get_state(config)
            if graph_state and graph_state.values:
                st.session_state.last_out = dict(graph_state.values)
            log("[interrupt] Graph paused at human_review node.")
        else:
            status.update(label=f"❌ Error: {err[:120]}", state="error")
            log(f"[error] {err}")
            st.stop()

    st.rerun()


# ============================================================
# RENDER OUTPUT (plan, evidence, preview, images)
# ============================================================
out = st.session_state.get("last_out")

if out:
    # ── Plan tab ──
    with tab_plan:
        plan_obj = out.get("plan")
        if not plan_obj:
            st.info("No plan yet.")
        else:
            plan_dict = plan_obj.model_dump() if hasattr(plan_obj, "model_dump") else plan_obj
            st.write(f"**Title:** {plan_dict.get('blog_title')}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Audience", plan_dict.get("audience", "—"))
            c2.metric("Tone", plan_dict.get("tone", "—"))
            c3.metric("Kind", plan_dict.get("blog_kind", "—"))
            tasks = plan_dict.get("tasks", [])
            if tasks:
                st.dataframe(pd.DataFrame([{
                    "id": t.get("id"), "title": t.get("title"),
                    "words": t.get("target_words"),
                    "code": t.get("requires_code"),
                    "citations": t.get("requires_citations"),
                } for t in tasks]).sort_values("id"), use_container_width=True, hide_index=True)

    # ── Evidence tab ──
    with tab_evidence:
        evidence = out.get("evidence") or []
        if not evidence:
            st.info("No evidence (closed_book mode or no Tavily key).")
        else:
            rows = []
            for e in evidence:
                ed = e.model_dump() if hasattr(e, "model_dump") else e
                rows.append({"title": ed.get("title"), "published": ed.get("published_at"),
                             "source": ed.get("source"), "url": ed.get("url")})
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── Preview tab ──
    with tab_preview:
        final_md = out.get("final") or ""
        if not final_md:
            st.info("Blog not generated yet.")
        else:
            render_markdown_with_local_images(final_md)
            plan_obj = out.get("plan")
            blog_title = (plan_obj.blog_title if hasattr(plan_obj, "blog_title")
                          else (plan_obj.get("blog_title") if isinstance(plan_obj, dict)
                                else extract_title_from_md(final_md, "blog")))
            md_filename = f"{safe_slug(blog_title)}.md"
            col1, col2 = st.columns(2)
            col1.download_button("⬇️ Download Markdown", data=final_md.encode(),
                                 file_name=md_filename, mime="text/markdown")
            col2.download_button("📦 Download Bundle (MD + images)",
                                 data=bundle_zip(final_md, md_filename, Path("images")),
                                 file_name=f"{safe_slug(blog_title)}_bundle.zip",
                                 mime="application/zip")

    # ── Images tab ──
    with tab_images:
        specs = out.get("image_specs") or []
        images_dir = Path("images")
        if not specs and not images_dir.exists():
            st.info("No images generated.")
        else:
            if specs:
                st.json(specs)
            if images_dir.exists():
                files = [p for p in images_dir.iterdir() if p.is_file()]
                for p in sorted(files):
                    st.image(str(p), caption=p.name, use_container_width=True)
                z = images_zip(images_dir)
                if z:
                    st.download_button("⬇️ Download Images", data=z,
                                       file_name="images.zip", mime="application/zip")

    # ── Logs tab ──
    with tab_logs:
        st.text_area("Event log", value="\n\n".join(st.session_state.logs[-80:]), height=400)


# ============================================================
# HUMAN-IN-THE-LOOP APPROVAL TAB
# ============================================================
with tab_approve:
    phase = st.session_state.phase

    if phase not in ("awaiting_approval", "done"):
        st.info("Generate a blog first. The approval panel appears after generation completes.")
    else:
        final_md = (out or {}).get("final", "") if out else ""
        plan_obj  = (out or {}).get("plan") if out else None
        blog_title = (plan_obj.blog_title if hasattr(plan_obj, "blog_title")
                      else (plan_obj.get("blog_title") if isinstance(plan_obj, dict) else "Blog"))

        if phase == "awaiting_approval":
            st.subheader("✅ Review your blog before publishing")
            st.caption("Read the **Preview** tab, then decide below.")

            with st.expander("✏️ Edit content before publishing (optional)", expanded=False):
                st.text_area(
                    "Edited markdown (leave blank to publish as-is)",
                    value=final_md,
                    height=500,
                    key="edit_area",
                )

            col_approve, col_reject = st.columns(2)

            with col_approve:
                if st.button("✅ Approve & Publish", type="primary", use_container_width=True):
                    config = {"configurable": {"thread_id": st.session_state.thread_id}}
                    content_to_publish = st.session_state.get("edit_area") or ""
                    try:
                        result = app.invoke(
                            Command(resume={
                                "decision": "approve",
                                "edited_content": content_to_publish,
                            }),
                            config=config,
                        )
                        st.session_state.last_out = result
                        st.session_state.phase = "done"
                        st.success("✅ Approved! Publishing in progress…")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error resuming graph: {e}")

            with col_reject:
                if st.button("❌ Reject (discard)", use_container_width=True):
                    config = {"configurable": {"thread_id": st.session_state.thread_id}}
                    try:
                        app.invoke(Command(resume={"decision": "reject", "edited_content": ""}),
                                   config=config)
                    except Exception:
                        pass
                    st.session_state.phase = "done"
                    st.warning("Blog rejected and discarded.")
                    st.rerun()

        elif phase == "done":
            decision = (out or {}).get("approval_decision", "")
            if decision == "approve":
                st.success("✅ Blog was approved and sent to publishers.")
            elif decision == "reject":
                st.error("❌ Blog was rejected.")
            else:
                st.info("Blog generation complete.")


# ============================================================
# PUBLISH RESULTS TAB
# ============================================================
with tab_publish:
    publish_results = (out or {}).get("publish_results") or {}

    if not publish_results:
        st.info("No publish results yet. Approve the blog to trigger publishing.")
    else:
        st.subheader("📢 Publish Results")
        for platform, result in publish_results.items():
            ok  = result.get("ok", False)
            url = result.get("url", "")
            err = result.get("error", "")
            with st.container(border=True):
                col1, col2 = st.columns([1, 4])
                col1.metric(platform.upper(), "✅ OK" if ok else "❌ Failed")
                if ok and url:
                    col2.markdown(f"[View post]({url})")
                elif err:
                    col2.error(err)

    # ── API key setup guide ──
    with st.expander("🔑 How to set up publishing API keys"):
        st.markdown("""
### LinkedIn
1. Go to [LinkedIn Developer Portal](https://developer.linkedin.com/) → create an app
2. Request `w_member_social` scope
3. Complete OAuth2 flow to get `access_token`
4. Add to `.env`:
```
LINKEDIN_ACCESS_TOKEN=your_token
LINKEDIN_PERSON_URN=urn:li:person:YOUR_ID
```
Get your URN by calling `https://api.linkedin.com/v2/me` with your token.

---
### X (Twitter)
1. Go to [developer.twitter.com](https://developer.twitter.com/) → create project + app
2. Enable **Read and Write** permissions
3. Generate Access Token & Secret
4. Add to `.env`:
```
X_API_KEY=...
X_API_SECRET=...
X_ACCESS_TOKEN=...
X_ACCESS_SECRET=...
```
Also run: `pip install tweepy`

---
### Dev.to
1. Go to [dev.to/settings/extensions](https://dev.to/settings/extensions) → generate API key
2. Add to `.env`:
```
DEVTO_API_KEY=your_key
DEVTO_PUBLISH=false   # true to publish immediately, false = draft
```

---
### Hashnode
1. Go to [hashnode.com/settings/developer](https://hashnode.com/settings/developer) → Personal Access Token
2. Find your Publication ID from your blog's dashboard URL
3. Add to `.env`:
```
HASHNODE_TOKEN=your_token
HASHNODE_PUBLICATION_ID=your_pub_id
```
        """)