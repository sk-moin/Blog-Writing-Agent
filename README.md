# 📝 AI Blog Writing & Publishing Agent

An end-to-end **Agentic AI system** that autonomously generates, reviews, and publishes technical blogs using LLMs, LangGraph workflows and multi-platform integrations.

---

## 🚀 Features

- 🤖 **Automated Blog Generation** using LLMs 
- 🔄 **Agentic Workflow (LangGraph)** with routing, planning, and execution
- 🔎 **Real-time Research Integration** via Tavily API
- 🧠 **RAG-style Content Enhancement** with evidence-based writing
- ✍️ **Human-in-the-Loop Review** (approve/edit/reject before publishing)
- 🖼️ **AI Image Generation** using Gemini API
- 🌐 **Multi-platform Publishing**
  - LinkedIn
  - X (Twitter)
  - Dev.to
  - Hashnode
- 📊 **Interactive UI** with Streamlit (preview, logs, downloads)

---

## 🏗️ Architecture

The system is built using a **LangGraph-based pipeline**:

1. **Router** → Decides research mode (closed/hybrid/open)
2. **Research** → Fetches real-time data (Tavily)
3. **Planner** → Creates structured blog outline
4. **Workers** → Generate blog sections in parallel
5. **Reducer** → Merges content + adds images
6. **Human Review** → Approval/edit step
7. **Publisher** → Publishes to selected platforms

---

## 🛠️ Tech Stack

- **Languages:** Python  
- **LLMs:** OpenRouter (multi-model fallback)  
- **Frameworks:** LangGraph, LangChain  
- **Frontend:** Streamlit  
- **APIs:** Tavily (search), Gemini (images)  
- **Deployment:** Docker, AWS  
- **Other Tools:** FastAPI, Pydantic, Tweepy  

---

## 📦 Installation

### 1. Clone Repository
```bash
git clone https://github.com/sk-moin/Blog-Writing-Agent.git
cd Blog-Writing-Agent
```
### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate   # (Linux/Mac)
venv\Scripts\activate      # (Windows)
```
### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

## 🔑 Environment Variables

Create a .env file in the root directory:
```bash
OPENROUTER_API_KEY=your_key
TAVILY_API_KEY=your_key
GOOGLE_API_KEY=your_key

# Optional (Publishing)
LINKEDIN_ACCESS_TOKEN=
LINKEDIN_PERSON_URN=
X_API_KEY=
X_API_SECRET=
X_ACCESS_TOKEN=
X_ACCESS_SECRET=
DEVTO_API_KEY=
HASHNODE_TOKEN=
HASHNODE_PUBLICATION_ID=
```

## ▶️ Run the Application
```bash
streamlit run app.py
```
