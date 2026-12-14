from typing import Any


def split_text_into_chunks(
    text: str,
    chunk_size: int = 800,
    overlap: int = 120,
    metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Split text into overlapping character chunks while preserving metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    base_meta = dict(metadata) if metadata else {}
    chunks: list[dict[str, Any]] = []
    step = chunk_size - overlap
    start = 0
    chunk_index = 0

    while start < len(cleaned):
        end = start + chunk_size
        chunk_text = cleaned[start:end].strip()
        if chunk_text:
            chunk_meta = {
                **base_meta,
                "chunk_index": chunk_index,
            }
            chunks.append({
                "text": chunk_text,
                "metadata": chunk_meta,
            })
            chunk_index += 1
        if end >= len(cleaned):
            break
        start += step

    return chunks