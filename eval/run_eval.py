import asyncio
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

from app.agent import run_mcp_agent
from app.ingest import ingest_pdf_to_chroma
from app.rag import NO_ANSWER_RESPONSE

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
QUESTIONS_PATH = EVAL_DIR / "questions.json"
SAMPLE_DOCS_DIR = PROJECT_ROOT / "sample_docs"

FIELDNAMES = [
    "id",
    "model",
    "category",
    "question",
    "tools_used",
    "answer",
    "citations",
    "citation_correct",
    "auto_correct",
    "manual_correct",
    "latency_sec",
]


def _ensure_sample_docs_indexed() -> None:
    if not SAMPLE_DOCS_DIR.exists():
        return
    for pdf_path in sorted(SAMPLE_DOCS_DIR.glob("*.pdf")):
        ingest_pdf_to_chroma(pdf_path)


def _check_citation(item: dict[str, Any], citations: list[dict[str, Any]]) -> int:
    if item.get("category") != "answerable":
        return 1 if len(citations) == 0 else 0
    exp_src = item.get("expected_source")
    exp_page = item.get("expected_page")
    if not exp_src:
        return 1 if len(citations) > 0 else 0
    for c in citations:
        if str(c.get("source", "")) == str(exp_src) and (
            exp_page is None or int(c.get("page", -1)) == int(exp_page)
        ):
            return 1
    return 0


def _auto_score(item: dict[str, Any], answer: str, tool_calls: list[dict[str, Any]]) -> int:
    cat = item.get("category", "")
    ans_lower = answer.lower().strip()
    is_dont_know = NO_ANSWER_RESPONSE.lower() in ans_lower or "don't know" in ans_lower

    if cat == "unanswerable":
        return 1 if is_dont_know else 0

    if cat == "tool_calc":
        expected = str(item.get("expected_answer", "")).strip()
        used_calc = any(t.get("tool") == "calculator" for t in tool_calls)
        return 1 if (used_calc and expected in answer.replace(",", "")) else 0

    if cat == "tool_list":
        used_list = any(t.get("tool") == "list_documents" for t in tool_calls)
        return 1 if (used_list and not is_dont_know) else 0

    return 0 if (is_dont_know or not ans_lower) else 1


async def run_evaluation(
    model: str | None = None,
    output_csv: Path | None = None,
    resume: bool = False,
) -> Path:
    _ensure_sample_docs_indexed()
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    active_model = model or os.getenv("LLM_MODEL", "qwen2.5:3b")
    csv_path = output_csv or (EVAL_DIR / "results.csv")

    existing_rows: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if resume and csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            existing_rows = list(csv.DictReader(f))
            done_ids = {r["id"] for r in existing_rows}

    if not resume or not csv_path.exists():
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDNAMES).writeheader()

    for idx, item in enumerate(questions, start=1):
        if item["id"] in done_ids:
            continue

        q_text = item["question"]
        t0 = time.perf_counter()
        result = await run_mcp_agent(question=q_text, top_k=6, model=active_model)
        elapsed_s = round(time.perf_counter() - t0, 2)

        answer = str(result.get("answer", "")).strip()
        citations = result.get("citations") or []
        tool_calls = result.get("tool_calls") or []
        tools_used = ",".join(t.get("tool", "") for t in tool_calls)

        cite_ok = _check_citation(item, citations)
        auto_ok = _auto_score(item, answer, tool_calls)

        row = {
            "id": item["id"],
            "model": active_model,
            "category": item["category"],
            "question": q_text,
            "tools_used": tools_used,
            "answer": answer,
            "citations": json.dumps(citations, ensure_ascii=False),
            "citation_correct": cite_ok,
            "auto_correct": auto_ok,
            "manual_correct": auto_ok,
            "latency_sec": elapsed_s,
        }
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDNAMES).writerow(row)

        print(f"[{idx:02d}/{len(questions)}] {item['id']} ({item['category']}) -> {elapsed_s}s | cite={cite_ok} | auto={auto_ok}")

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    latencies = [float(r["latency_sec"]) for r in all_rows]
    citation_scores = [int(r["citation_correct"]) for r in all_rows]
    auto_scores = [int(r["auto_correct"]) for r in all_rows]
    dont_know_scores = [int(r["auto_correct"]) for r in all_rows if r["category"] == "unanswerable"]

    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    cite_rate = round((sum(citation_scores) / len(citation_scores)) * 100, 1) if citation_scores else 0.0
    dk_rate = round((sum(dont_know_scores) / len(dont_know_scores)) * 100, 1) if dont_know_scores else 0.0
    auto_rate = round((sum(auto_scores) / len(auto_scores)) * 100, 1) if auto_scores else 0.0

    print("\n--- Evaluation Summary ---")
    print(f"Model:                  {active_model}")
    print(f"Questions evaluated:    {len(all_rows)}")
    print(f"Auto correctness:       {auto_rate}% ({sum(auto_scores)}/{len(all_rows)})")
    print(f"Citation correctness:   {cite_rate}% ({sum(citation_scores)}/{len(all_rows)})")
    print(f"Don't-know correctness: {dk_rate}% ({sum(dont_know_scores)}/{len(dont_know_scores)})")
    print(f"Average response time:  {avg_latency}s")
    print(f"Saved results to:       {csv_path}")

    return csv_path


if __name__ == "__main__":
    asyncio.run(run_evaluation())