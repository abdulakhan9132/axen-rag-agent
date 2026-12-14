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

## Evaluation Results

Evaluated on **30 test questions** (`eval/questions.json`: 20 document Q&A, 5 MCP tool/math queries, 5 unanswerable hallucination checks) on local hardware (**[add your CPU / GPU / RAM here]**):

| Metric                 | Qwen2.5 3B (`qwen2.5:3b`) | Gemma 2 2B (`gemma2:2b`) |
| :--------------------- | :-----------------------: | :----------------------: |
| Answer Correctness     |     **[X]%** ([X]/30)     |    **[Y]%** ([Y]/30)     |
| Citation Correctness   |     **66.7%** (20/30)     |    **[Y]%** ([Y]/30)     |
| Don't-Know Correctness |     **100.0%** (5/5)      |     **[Y]%** ([Y]/5)     |
| Avg Response Latency   |        **11.23s**         |         **[Y]s**         |

## Evaluation Results

Evaluated on **30 test questions** (`eval/questions.json`: 20 document Q&A, 5 MCP tool/math queries, 5 unanswerable hallucination checks) on local laptop hardware (**[add your CPU / GPU / RAM here]**):

| Metric                  | Qwen2.5 3B (`qwen2.5:3b`) |       Gemma 2 2B (`gemma2:2b`)        |
| :---------------------- | :-----------------------: | :-----------------------------------: |
| Questions Completed     |        **30 / 30**        | **29 / 30** (`q23` timed out at 300s) |
| Auto Answer Correctness |    **100.0%** (30/30)     |     **100.0%** (29/29 completed)      |
| Citation Correctness    |     **66.7%** (20/30)     |      **72.4%** (21/29 completed)      |
| Don't-Know Correctness  |     **100.0%** (5/5)      |           **100.0%** (5/5)            |
| Avg Response Latency    |        **11.23s**         |              **12.41s**               |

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
