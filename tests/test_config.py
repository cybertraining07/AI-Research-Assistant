from app.core.config import get_settings


def test_default_settings(monkeypatch):
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_CHAT_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_TIMEOUT_SECONDS", raising=False)

    settings = get_settings()

    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.ollama_chat_model == "qwen3:4b-instruct"
    assert settings.ollama_embedding_model == "nomic-embed-text"
    assert settings.ollama_timeout_seconds == 180.0


def test_environment_variable_overrides(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/")
    monkeypatch.setenv("OLLAMA_CHAT_MODEL", "custom-chat-model")
    monkeypatch.setenv("OLLAMA_EMBEDDING_MODEL", "custom-embedding-model")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "60")

    settings = get_settings()

    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ollama_chat_model == "custom-chat-model"
    assert settings.ollama_embedding_model == "custom-embedding-model"
    assert settings.ollama_timeout_seconds == 60.0


def test_invalid_timeout_is_rejected(monkeypatch):
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "0")

    try:
        get_settings()
        assert False, "Expected ValueError for zero timeout"
    except ValueError as exc:
        assert "must be positive" in str(exc)
