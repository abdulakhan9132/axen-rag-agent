# AXEN RAG Agent

> **Chat with your own documents, fully local — RAG with page citations, MCP tools, and measured evaluation. No cloud API, no data leaving the laptop.**

![Demo](docs/demo.gif)

---

## Architecture

```text
+-------------+     +------------------+     +-----------------------+
|  PDF Files  | --> |  pypdf + Chunker | --> |  nomic-embed-text     |
|  (Upload)   |     | (800 chars, 120) |     |  (Ollama Embeddings)  |
+-------------+     +------------------+     +-----------------------+
                                                         |
                                                         v
+-------------+     +------------------+     +-----------------------+
|   Web UI    | <-- |  FastAPI Server  | <-- |   ChromaDB (Local)    |
| (HTML/JS)   |     | /upload /ask     |     |   Persistent Vectors  |
+-------------+     +------------------+     +-----------------------+
                            |                            ^
                            v                            |
                    +---------------+          +-------------------+
                    |  MCP Agent    | <------> |   MCP Server      |
                    | (Qwen2.5 3B)  |   stdio  | - search_documents|
                    +---------------+          | - list_documents  |
                            |                  | - calculator      |
                            v                  +-------------------+
              Grounded Answer + [file, page] Citations
```

# 1. Install Ollama from [https://ollama.com](https://ollama.com), start the service, and pull models

ollama pull qwen2.5:3b
ollama pull nomic-embed-text

# 2. Clone the repository and install dependencies

git clone [https://github.com/abdulakhan9132/axen-rag-agent.git](https://github.com/abdulakhan9132/axen-rag-agent.git)
cd axen-rag-agent
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Run the web app, tests, and evaluation

uvicorn app.main:app --reload --port 8000
pytest
python -m eval.run_eval
