import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.llm import generate_chat_response
from app.rag import NO_ANSWER_RESPONSE, SYSTEM_PROMPT, _build_context_block, _extract_citations

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ROUTER_PROMPT = """You are a tool-routing controller for AXEN RAG Agent.
Available MCP tools:
1. search_documents(query: str, top_k: int = 6) -> Search uploaded PDFs for facts, definitions, skills, requirements, or numbers.
2. list_documents() -> List all uploaded PDF filenames and their chunk counts.
3. calculator(expression: str) -> Safely evaluate arithmetic math expressions (+, -, *, /, //, %, **, parentheses).

Given the user's question, return ONLY valid JSON with a list of tool calls to run:
{"tool_calls": [{"name": "tool_name", "arguments": {...}}]}

Rules:
- For questions about uploaded files/inventory ("what files/documents are uploaded/indexed?"), call list_documents with {}.
- For pure math questions ("what is 125 * 14 + 30?"), call calculator with {"expression": "125 * 14 + 30"}.
- For questions about document content, call search_documents with {"query": "<concise search query>", "top_k": 6}.
- If a question asks to calculate something based on document info, call search_documents first.
- Output ONLY raw JSON, no markdown fences or extra text."""


def _parse_router_json(raw: str, fallback_query: str) -> list[dict[str, Any]]:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned)
        calls = parsed.get("tool_calls", [])
        if isinstance(calls, list) and calls:
            valid = []
            for item in calls[:3]:
                if isinstance(item, dict) and item.get("name") in {
                    "search_documents",
                    "list_documents",
                    "calculator",
                }:
                    args = item.get("arguments") or {}
                    if isinstance(args, dict):
                        valid.append({"name": item["name"], "arguments": args})
            if valid:
                return valid
    except Exception:
        pass

    return [{"name": "search_documents", "arguments": {"query": fallback_query, "top_k": 6}}]


def _extract_mcp_payload(call_result: Any) -> Any:
    """Extract structured JSON/dict output from an MCP CallToolResult."""
    if getattr(call_result, "structuredContent", None) is not None:
        return call_result.structuredContent
    texts: list[str] = []
    for block in getattr(call_result, "content", []) or []:
        text_val = getattr(block, "text", None)
        if text_val is not None:
            texts.append(text_val)
    joined = "\n".join(texts).strip()
    if not joined:
        return {}
    try:
        return json.loads(joined)
    except Exception:
        return {"raw": joined}


async def run_mcp_agent(
    question: str,
    top_k: int = 6,
    model: str | None = None,
) -> dict[str, Any]:
    """Run MCP-connected agent: decide tool -> invoke via MCP server -> synthesize grounded answer."""
    cleaned_q = question.strip()
    if not cleaned_q:
        return {
            "question": question,
            "answer": NO_ANSWER_RESPONSE,
            "citations": [],
            "sources": [],
            "tool_calls": [],
        }

    router_raw = generate_chat_response(
        messages=[
            {"role": "system", "content": ROUTER_PROMPT},
            {"role": "user", "content": cleaned_q},
        ],
        model=model,
        temperature=0.0,
    )
    planned_calls = _parse_router_json(router_raw, fallback_query=cleaned_q)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=str(PROJECT_ROOT),
    )

    tool_logs: list[dict[str, Any]] = []
    retrieved_chunks: list[dict[str, Any]] = []
    tool_context_sections: list[str] = []

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            for call in planned_calls:
                tool_name = call["name"]
                tool_args = dict(call["arguments"])
                if tool_name == "search_documents":
                    tool_args.setdefault("query", cleaned_q)
                    tool_args["top_k"] = top_k

                t0 = time.perf_counter()
                mcp_result = await session.call_tool(tool_name, arguments=tool_args)
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
                payload = _extract_mcp_payload(mcp_result)

                tool_logs.append({
                    "tool": tool_name,
                    "arguments": tool_args,
                    "output": payload,
                    "duration_ms": elapsed_ms,
                })

                if tool_name == "search_documents" and isinstance(payload, dict):
                    hits = payload.get("results", [])
                    if isinstance(hits, list):
                        retrieved_chunks.extend(hits)
                        if hits:
                            tool_context_sections.append(_build_context_block(hits))
                elif tool_name == "list_documents":
                    tool_context_sections.append(
                        f"[MCP Tool: list_documents]\n{json.dumps(payload, indent=2)}"
                    )
                elif tool_name == "calculator":
                    tool_context_sections.append(
                        f"[MCP Tool: calculator]\n{json.dumps(payload, indent=2)}"
                    )

    if not tool_context_sections:
        return {
            "question": cleaned_q,
            "answer": NO_ANSWER_RESPONSE,
            "citations": [],
            "sources": [],
            "tool_calls": tool_logs,
        }

    # If only calculator/list_documents ran, allow answering directly from those tool outputs
    used_non_doc_tool = any(t["tool"] in {"calculator", "list_documents"} for t in tool_logs)
    system_instruction = SYSTEM_PROMPT
    if used_non_doc_tool and not retrieved_chunks:
        system_instruction = (
            "You are AXEN RAG Agent. Answer the user's question accurately and concisely "
            "using ONLY the provided MCP tool output. Do not invent facts."
        )

    combined_context = "\n\n".join(tool_context_sections)
    answer = generate_chat_response(
        messages=[
            {"role": "system", "content": system_instruction},
            {
                "role": "user",
                "content": f"Context & Tool Outputs:\n{combined_context}\n\nQuestion: {cleaned_q}",
            },
        ],
        model=model,
        temperature=0.1,
    )
    if not answer:
        answer = NO_ANSWER_RESPONSE

    citations = _extract_citations(answer, retrieved_chunks) if retrieved_chunks else []

    return {
        "question": cleaned_q,
        "answer": answer,
        "citations": citations,
        "sources": retrieved_chunks,
        "tool_calls": tool_logs,
    }