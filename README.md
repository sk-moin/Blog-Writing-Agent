# 📝 Content Writer & Publisher Agent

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
git clone https://github.com/sk-moin/Content-Writer-and-Publisher-Agent.git
cd Content-Writer-and-Publisher-Agent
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
OPENAI_API_KEY=your_key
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

## AWS CI/CD Deployment

### 1. Login to AWS console.

### 2. Create IAM user for deployment

	#with specific access

	1. EC2 access : It is virtual machine

	2. ECR: Elastic Container registry to save your docker image in aws


	#Description: About the deployment

	1. Build docker image of the source code

	2. Push your docker image to ECR

	3. Launch Your EC2 

	4. Pull Your image from ECR in EC2

	5. Lauch your docker image in EC2

	#Policy:

	1. AmazonEC2ContainerRegistryFullAccess

	2. AmazonEC2FullAccess

	
### 3. Create ECR repo to store/save docker image
    - Save the URI: 412913487878.dkr.ecr.ap-south-1.amazonaws.com/Content-Writer-and-Publisher-Agent

	
### 4. Create EC2 machine (Ubuntu) 

### 5. Open EC2 and Install docker in EC2 Machine:
	
	
	#optinal

	sudo apt-get update -y

	sudo apt-get upgrade
	
	#required

	curl -fsSL https://get.docker.com -o get-docker.sh

	sudo sh get-docker.sh

	sudo usermod -aG docker ubuntu

	newgrp docker
	
### 6. Configure EC2 as self-hosted runner:
    setting>actions>runner>new self hosted runner> choose os> then run command one by one


### 7. Setup github secrets:

   - AWS_ACCESS_KEY_ID
   - AWS_SECRET_ACCESS_KEY
   - AWS_DEFAULT_REGION
   - ECR_REPO
   - OPENAI_API_KEY
   - TAVILY_API_KEY
   - GOOGLE_API_KEY
   

