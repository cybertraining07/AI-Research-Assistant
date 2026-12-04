import httpx

from app.core.config import get_settings


def generate_embedding(text: str) -> list[float]:
    """Generate an embedding vector using Ollama."""

    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    settings = get_settings()

    payload = {
        "model": settings.ollama_embedding_model,
        "input": text,
    }

    try:
        response = httpx.post(
            f"{settings.ollama_base_url}/api/embed",
            json=payload,
            timeout=settings.ollama_timeout_seconds,
        )
        response.raise_for_status()

        result = response.json()
        embeddings = result.get("embeddings")

        if (
            not isinstance(embeddings, list)
            or not embeddings
            or not isinstance(embeddings[0], list)
            or not embeddings[0]
            or not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                for value in embeddings[0]
            )
        ):
            raise RuntimeError(
                "Ollama returned an empty or invalid embedding."
            )

        return embeddings[0]

    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"Could not generate embedding: {exc}"
        ) from exc

    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(
            f"Ollama returned an invalid embedding response: {exc}"
        ) from exc
