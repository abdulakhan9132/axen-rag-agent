import os
import requests

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")


def generate_chat_response(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = 0.1,
) -> str:
    """Send chat messages to local Ollama and return the assistant reply."""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": model or LLM_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()
    content = data.get("message", {}).get("content", "")
    return content.strip()