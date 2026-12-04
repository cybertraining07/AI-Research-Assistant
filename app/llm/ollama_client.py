import httpx

from app.core.config import get_settings


def generate_response(
    prompt: str,
    model: str | None = None,
) -> str:
    """Generate a response using a locally hosted Ollama model."""

    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    settings = get_settings()
    selected_model = model or settings.ollama_chat_model

    payload = {
        "model": selected_model,
        "prompt": prompt,
        "stream": False,
    }

    try:
        response = httpx.post(
            f"{settings.ollama_base_url}/api/generate",
            json=payload,
            timeout=settings.ollama_timeout_seconds,
        )
        response.raise_for_status()

        result = response.json()
        answer = result.get("response")

        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError(
                "Ollama returned an empty or invalid response."
            )

        return answer

    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"Could not communicate with Ollama: {exc}"
        ) from exc

    except (ValueError, KeyError) as exc:
        raise RuntimeError(
            f"Ollama returned an invalid response: {exc}"
        ) from exc
