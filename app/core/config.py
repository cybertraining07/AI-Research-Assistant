from dataclasses import dataclass
import os

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str
    ollama_chat_model: str
    ollama_embedding_model: str
    ollama_timeout_seconds: float


def get_settings() -> Settings:
    """Load application settings from environment variables."""

    load_dotenv()

    base_url = os.getenv(
        "OLLAMA_BASE_URL",
        "http://127.0.0.1:11434",
    ).rstrip("/")

    timeout = float(
        os.getenv("OLLAMA_TIMEOUT_SECONDS", "180")
    )

    if timeout <= 0:
        raise ValueError("OLLAMA_TIMEOUT_SECONDS must be positive.")

    return Settings(
        ollama_base_url=base_url,
        ollama_chat_model=os.getenv(
            "OLLAMA_CHAT_MODEL",
            "qwen3:4b-instruct",
        ),
        ollama_embedding_model=os.getenv(
            "OLLAMA_EMBEDDING_MODEL",
            "nomic-embed-text",
        ),
        ollama_timeout_seconds=timeout,
    )
