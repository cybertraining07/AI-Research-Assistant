
import httpx

OLLAMA_URL = "http://localhost:11434"
EMBEDDING_MODEL = "nomic-embed-text"


def generate_embedding(text: str) -> list[float]:
    """Generate an embedding vector using Ollama."""

    if not text.strip():
        raise ValueError("Text cannot be empty.")

    payload = {
        "model": EMBEDDING_MODEL,
        "input": text,
    }

    try:
        response = httpx.post(
            f"{OLLAMA_URL}/api/embed",
            json=payload,
            timeout=120.0,
        )
        response.raise_for_status()

        result = response.json()
        embeddings = result["embeddings"]

        if not embeddings or not embeddings[0]:
            raise RuntimeError("Ollama returned an empty embedding.")

        return embeddings[0]

    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"Could not generate embedding: {exc}"
        ) from exc
