from app.ingest import ingest_pdf_to_chroma
from app.rag import NO_ANSWER_RESPONSE, answer_question


def test_rag_grounded_and_unknown_questions():
    ingest_pdf_to_chroma("sample_docs/sample.pdf")

    res_known = answer_question("Which LLM and vector database are mentioned?")
    print("\nKnown Q:", res_known["question"])
    print("Answer:", res_known["answer"])
    print("Citations:", res_known["citations"])
    assert len(res_known["answer"]) > 0
    assert len(res_known["citations"]) > 0

    res_unknown = answer_question("What is the CEO's salary in 2026?")
    print("\nUnknown Q:", res_unknown["question"])
    print("Answer:", res_unknown["answer"])
    assert NO_ANSWER_RESPONSE.lower() in res_unknown["answer"].lower()