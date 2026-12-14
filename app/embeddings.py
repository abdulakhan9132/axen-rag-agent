import os
import requests

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


def get_embedding(text: str) -> list[float]:
    """Generate a single embedding vector using local Ollama."""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    if "embedding" not in data:
        raise RuntimeError(f"Unexpected Ollama embedding response: {data}")
    return data["embedding"]


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate embedding vectors for a list of strings."""
    return [get_embedding(text) for text in texts]