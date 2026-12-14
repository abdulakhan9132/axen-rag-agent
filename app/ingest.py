import os
from pathlib import Path
from typing import Any

import chromadb
from pypdf import PdfReader

from app.chunking import split_text_into_chunks
from app.embeddings import get_embeddings

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = "axen_docs"


def get_chroma_collection():
    """Return the persistent local ChromaDB collection."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def extract_pdf_pages(pdf_path: str | Path) -> list[dict[str, Any]]:
    """Extract non-empty text per page (1-indexed page numbers) from a PDF."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    reader = PdfReader(str(path))
    pages: list[dict[str, Any]] = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = " ".join(raw_text.split())
        if cleaned:
            pages.append({
                "source": path.name,
                "page": page_num,
                "text": cleaned,
            })

    return pages


def load_and_chunk_pdf(
    pdf_path: str | Path,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[dict[str, Any]]:
    """Load a PDF and return page-tagged chunks ready for embedding."""
    path = Path(pdf_path)
    pages = extract_pdf_pages(path)
    all_chunks: list[dict[str, Any]] = []

    for page_item in pages:
        page_chunks = split_text_into_chunks(
            text=page_item["text"],
            chunk_size=chunk_size,
            overlap=overlap,
            metadata={
                "source": page_item["source"],
                "page": page_item["page"],
            },
        )
        all_chunks.extend(page_chunks)

    return all_chunks


def ingest_pdf_to_chroma(
    pdf_path: str | Path,
    chunk_size: int = 800,
    overlap: int = 120,
) -> dict[str, Any]:
    """Embed a PDF's chunks and upsert them into ChromaDB without duplicates."""
    path = Path(pdf_path)
    chunks = load_and_chunk_pdf(path, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return {"source": path.name, "chunks_added": 0, "total_in_db": 0}

    collection = get_chroma_collection()

    # Delete any existing chunks from this same source file so re-uploads never duplicate
    collection.delete(where={"source": path.name})

    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    ids = [
        f"{c['metadata']['source']}::p{c['metadata']['page']}::c{c['metadata']['chunk_index']}"
        for c in chunks
    ]
    embeddings = get_embeddings(texts)

    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    return {
        "source": path.name,
        "chunks_added": len(chunks),
        "total_in_db": collection.count(),
    }