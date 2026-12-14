from pathlib import Path
from typing import Any

from pypdf import PdfReader

from app.chunking import split_text_into_chunks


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