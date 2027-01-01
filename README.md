# GenAI Series

This repository contains my code, Jupyter notebooks, and projects as I learn about Generative AI. I'll be exploring different concepts, working with various libraries and frameworks, building applications, and documenting what I learn along the way.

## What's inside?

- `notebooks/` — Jupyter notebooks, experiments, and practical implementations
- `apps/` — Small applications and projects built while learning Generative AI
- `data/` — Datasets and other resources used in experiments
- `requirements.txt` — Python libraries used in the project

## Topics Covered

- **Generative AI** — LLMs, prompts, and practical applications
- **LangChain** — Building LLM applications and working with tools
- **LangGraph** — Building stateful workflows and AI agents
- **LangSmith** — Tracing, debugging, and evaluating LLM applications
- **LangServe** — Exposing LangChain applications through REST APIs
- **FastAPI** — Building REST APIs and backend applications
- **RAG** — Retrieval-Augmented Generation and vector databases
- **Streamlit** — Building interactive AI applications
- **Ollama** — Running open-source language models locally

## Getting started

Clone the repository:

```bash
git clone https://github.com/SAWAL52/GENAI_SERIES_PRACTICE.git
cd GENAI_SERIES_PRACTICE
```

Create and activate a virtual environment:

```bash
python3 -m venv env
source env/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open a notebook from the `notebooks/` folder to get started.

## Environment Variables

Some notebooks and applications require API keys or additional configuration.

Create a local `.env` file and add the required credentials:

```env
GROQ_API_KEY=your_api_key
OPENAI_API_KEY=your_api_key
LANGSMITH_API_KEY=your_api_key
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=your_project_name
```

Only add the credentials required by the application you are running. Never commit your actual `.env` file to GitHub.

## Note

This repository is a work in progress. I'll continue adding new experiments, implementations, and projects as I explore Generative AI and related technologies.