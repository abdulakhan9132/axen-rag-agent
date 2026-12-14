from app.ingest import ingest_pdf_to_chroma
from app.retriever import retrieve_top_k


def test_retrieve_top_k_relevance():
    ingest_pdf_to_chroma("sample_docs/sample.pdf")

    questions = [
        ("Which LLM and embedding models are used?", 1),
        ("What chunk size and overlap are configured?", 1),
        ("Which vector database and web framework are used?", 2),
        ("How many test questions are evaluated?", 2),
        ("What is the capital of Mars?", None),
    ]

    for query, expected_page in questions:
        results = retrieve_top_k(query, top_k=4)
        assert len(results) > 0
        top = results[0]
        print(
            f"\nQ: {query}\n"
            f"  Top hit -> [{top['source']}, p.{top['page']}] "
            f"(score={top['score']}) {top['text'][:95]}..."
        )
        if expected_page is not None:
            assert top["page"] == expected_page