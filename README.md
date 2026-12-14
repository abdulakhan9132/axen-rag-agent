# AXEN RAG Agent

Chat with your own documents, fully local — RAG with citations, MCP tools, and measured evaluation. No cloud API, no data leaving the laptop.

<!-- TODO (Day 13): Add demo GIF here -->

## Architecture

<!-- TODO (Day 13): Add docs/architecture.png -->

`PDF -> chunks -> embeddings -> Chroma -> retriever -> Qwen (Ollama) -> answer + citations` (with MCP tools connected to the agent)

## Tech Stack

| Layer          | Choice                               |
| :------------- | :----------------------------------- |
| LLM            | Qwen2.5 3B via Ollama (`qwen2.5:3b`) |
| Embeddings     | `nomic-embed-text` via Ollama        |
| Vector DB      | ChromaDB (local, persistent)         |
| Backend        | Python + FastAPI + Uvicorn           |
| PDF Parser     | `pypdf`                              |
| MCP            | Official MCP Python SDK (`FastMCP`)  |
| Frontend       | HTML / CSS / JS served by FastAPI    |
| Testing & Eval | `pytest` + custom evaluation script  |

## Setup

```bash
# 1. Install Ollama from [https://ollama.com](https://ollama.com) and start the service
ollama pull qwen2.5:3b
ollama pull nomic-embed-text

# 2. Create virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```