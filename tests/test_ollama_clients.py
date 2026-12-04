import httpx
import pytest

from app.llm import ollama_client
from app.retrieval import embeddings
from app.core.config import Settings


@pytest.fixture
def settings(monkeypatch):
    config = Settings(
        ollama_base_url="http://127.0.0.1:11434",
        ollama_chat_model="qwen3:4b-instruct",
        ollama_embedding_model="nomic-embed-text",
        ollama_timeout_seconds=180.0,
    )

    monkeypatch.setattr(ollama_client, "get_settings", lambda: config)
    monkeypatch.setattr(embeddings, "get_settings", lambda: config)

    return config


def mock_response(data, status_code=200):
    request = httpx.Request("POST", "http://testserver")
    return httpx.Response(
        status_code,
        json=data,
        request=request,
    )


def test_generate_response_success(settings, monkeypatch):
    def fake_post(url, json, timeout):
        assert url.endswith("/api/generate")
        assert json["model"] == "qwen3:4b-instruct"
        assert json["prompt"] == "Explain RAG"
        assert json["stream"] is False
        assert timeout == 180.0

        return mock_response({
            "response": "RAG combines retrieval and generation."
        })

    monkeypatch.setattr(ollama_client.httpx, "post", fake_post)

    assert ollama_client.generate_response("Explain RAG") == (
        "RAG combines retrieval and generation."
    )


def test_generate_response_custom_model(settings, monkeypatch):
    def fake_post(url, json, timeout):
        assert json["model"] == "custom-model"
        return mock_response({"response": "Custom response"})

    monkeypatch.setattr(ollama_client.httpx, "post", fake_post)

    assert ollama_client.generate_response(
        "Hello",
        model="custom-model",
    ) == "Custom response"


def test_generate_response_rejects_empty_prompt():
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        ollama_client.generate_response("   ")


def test_generate_response_connection_error(settings, monkeypatch):
    def fake_post(*args, **kwargs):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(ollama_client.httpx, "post", fake_post)

    with pytest.raises(RuntimeError, match="Could not communicate"):
        ollama_client.generate_response("Hello")


def test_generate_response_invalid_response(settings, monkeypatch):
    def fake_post(*args, **kwargs):
        return mock_response({"unexpected": "data"})

    monkeypatch.setattr(ollama_client.httpx, "post", fake_post)

    with pytest.raises(RuntimeError, match="invalid response"):
        ollama_client.generate_response("Hello")


def test_generate_embedding_success(settings, monkeypatch):
    def fake_post(url, json, timeout):
        assert url.endswith("/api/embed")
        assert json["model"] == "nomic-embed-text"
        assert json["input"] == "Artificial intelligence"
        assert timeout == 180.0

        return mock_response({
            "embeddings": [[0.1, 0.2, 0.3]]
        })

    monkeypatch.setattr(embeddings.httpx, "post", fake_post)

    assert embeddings.generate_embedding(
        "Artificial intelligence"
    ) == [0.1, 0.2, 0.3]


def test_generate_embedding_rejects_empty_text():
    with pytest.raises(ValueError, match="Text cannot be empty"):
        embeddings.generate_embedding("   ")


def test_generate_embedding_connection_error(settings, monkeypatch):
    def fake_post(*args, **kwargs):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(embeddings.httpx, "post", fake_post)

    with pytest.raises(RuntimeError, match="Could not generate embedding"):
        embeddings.generate_embedding("AI research")


def test_generate_embedding_invalid_response(settings, monkeypatch):
    def fake_post(*args, **kwargs):
        return mock_response({"embeddings": []})

    monkeypatch.setattr(embeddings.httpx, "post", fake_post)

    with pytest.raises(RuntimeError, match="invalid embedding"):
        embeddings.generate_embedding("AI research")
