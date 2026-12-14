import re
from typing import Any

from app.llm import generate_chat_response
from app.retriever import retrieve_top_k

NO_ANSWER_RESPONSE = "I don't know from the documents."

SYSTEM_PROMPT = """You are AXEN RAG Agent, a strict document-grounded assistant.
Follow these rules strictly:
1. Answer ONLY using the provided context chunks. Do not use outside knowledge or guess.
2. Cite every factual claim inline using the exact format [file, page] (for example: [sample.pdf, 1]).
3. If the provided context does not contain enough information to answer the question, reply with:
   "I don't know from the documents."
4. Keep answers concise, clear, and factual."""


def _build_context_block(chunks: list[dict[str, Any]]) -> str:
    formatted: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        source = chunk.get("source", "unknown")
        page = chunk.get("page", "?")
        text = chunk.get("text", "")
        formatted.append(f"[Source {idx}: {source}, page {page}]\n{text}")
    return "\n\n".join(formatted)


def _extract_citations(answer_text: str, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract [file, page] citations from the answer, falling back to top sources if needed."""
    if answer_text.strip() == NO_ANSWER_RESPONSE:
        return []

    found: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for match in re.finditer(r"\[([^,\[\]]+),\s*(?:p\.?\s*)?(\d+)\]", answer_text):
        source = match.group(1).strip()
        page = int(match.group(2).strip())
        key = (source, str(page))
        if key not in seen:
            seen.add(key)
            found.append({"source": source, "page": page})

    if not found and chunks:
        top = chunks[0]
        found.append({"source": top.get("source", "unknown"), "page": top.get("page", 0)})

    return found


def answer_question(
    question: str,
    top_k: int = 4,
    model: str | None = None,
) -> dict[str, Any]:
    """Run full RAG pipeline: retrieve top-k chunks -> generate grounded answer + citations."""
    cleaned_q = question.strip()
    if not cleaned_q:
        return {
            "question": question,
            "answer": NO_ANSWER_RESPONSE,
            "citations": [],
            "sources": [],
        }

    chunks = retrieve_top_k(cleaned_q, top_k=top_k)
    if not chunks:
        return {
            "question": cleaned_q,
            "answer": NO_ANSWER_RESPONSE,
            "citations": [],
            "sources": [],
        }

    context_block = _build_context_block(chunks)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{context_block}\n\nQuestion: {cleaned_q}",
        },
    ]

    answer = generate_chat_response(messages=messages, model=model, temperature=0.1)
    if not answer:
        answer = NO_ANSWER_RESPONSE

    citations = _extract_citations(answer, chunks)

    return {
        "question": cleaned_q,
        "answer": answer,
        "citations": citations,
        "sources": chunks,
    }
