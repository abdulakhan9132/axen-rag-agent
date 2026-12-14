from typing import Any

from app.embeddings import get_embedding
from app.ingest import get_chroma_collection


def retrieve_top_k(query: str, top_k: int = 4) -> list[dict[str, Any]]:
    """Return the top-k most relevant document chunks from ChromaDB."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    collection = get_chroma_collection()
    total_docs = collection.count()
    if total_docs == 0:
        return []

    query_embedding = get_embedding(cleaned_query)
    n_results = min(top_k, total_docs)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved: list[dict[str, Any]] = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        retrieved.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "page": meta.get("page", 0),
            "chunk_index": meta.get("chunk_index", 0),
            "score": round(1.0 - float(dist), 4),
        })

    return retrieved