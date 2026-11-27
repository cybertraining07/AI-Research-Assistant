
import httpx


OLLAMA_URL = "http://localhost:11434"


def generate_response(
    prompt: str,
    model: str = "qwen2.5:1.5b",
) -> str:
    """Generate a response using a locally hosted Ollama model."""

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }

    try:
        response = httpx.post(
            f"{OLLAMA_URL}/api/generate",
            json=payload,
            timeout=120.0,
        )
        response.raise_for_status()

        result = response.json()
        return result["response"]

    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"Could not communicate with Ollama: {exc}"
        ) from exc
