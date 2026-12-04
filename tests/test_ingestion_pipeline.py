
from unittest.mock import patch

import pytest

from app.ingestion import pipeline
from app.retrieval import vector_store


@pytest.fixture
def isolated_store(tmp_path, monkeypatch):
    database_path = tmp_path / "vector_store.sqlite3"
    legacy_path = tmp_path / "vector_store.json"

    monkeypatch.setattr(vector_store, "DB_PATH", database_path)
    monkeypatch.setattr(vector_store, "LEGACY_STORE_PATH", legacy_path)

    return database_path


@pytest.fixture
def sample_document(tmp_path):
    document = tmp_path / "research.txt"
    document.write_text("Original research content.", encoding="utf-8")
    return document


def test_first_ingestion_creates_version_one(
    isolated_store,
    sample_document,
):
    with patch(
        "app.ingestion.pipeline.extract_text",
        return_value="Original research content.",
    ), patch(
        "app.ingestion.pipeline.split_text",
        return_value=["Original research content."],
    ), patch(
        "app.ingestion.pipeline.generate_embedding",
        return_value=[0.1, 0.2, 0.3],
    ) as mock_embedding:

        result = pipeline.ingest_document(str(sample_document))

    assert result["filename"] == "research.txt"
    assert result["chunks_created"] == 1
    assert result["embeddings_generated"] == 1
    assert result["skipped"] is False
    assert result["version"] == 1
    mock_embedding.assert_called_once()

    metadata = vector_store.get_document_metadata("research.txt")

    assert metadata is not None
    assert metadata["version"] == 1
    assert metadata["chunk_count"] == 1
    assert metadata["file_hash"]


def test_unchanged_document_skips_embedding_generation(
    isolated_store,
    sample_document,
):
    with patch(
        "app.ingestion.pipeline.extract_text",
        return_value="Original research content.",
    ), patch(
        "app.ingestion.pipeline.split_text",
        return_value=["Original research content."],
    ), patch(
        "app.ingestion.pipeline.generate_embedding",
        return_value=[0.1, 0.2, 0.3],
    ):
        first_result = pipeline.ingest_document(str(sample_document))

    assert first_result["version"] == 1

    with patch(
        "app.ingestion.pipeline.extract_text",
    ) as mock_extract, patch(
        "app.ingestion.pipeline.generate_embedding",
    ) as mock_embedding:

        second_result = pipeline.ingest_document(str(sample_document))

    assert second_result["skipped"] is True
    assert second_result["reason"] == "Document unchanged"
    assert second_result["embeddings_generated"] == 0
    assert second_result["version"] == 1

    mock_extract.assert_not_called()
    mock_embedding.assert_not_called()


def test_modified_document_creates_new_version(
    isolated_store,
    sample_document,
):
    with patch(
        "app.ingestion.pipeline.extract_text",
        return_value="Original research content.",
    ), patch(
        "app.ingestion.pipeline.split_text",
        return_value=["Original research content."],
    ), patch(
        "app.ingestion.pipeline.generate_embedding",
        return_value=[0.1, 0.2, 0.3],
    ):
        first_result = pipeline.ingest_document(str(sample_document))

    assert first_result["version"] == 1

    sample_document.write_text(
        "Updated research content with new information.",
        encoding="utf-8",
    )

    with patch(
        "app.ingestion.pipeline.extract_text",
        return_value="Updated research content with new information.",
    ), patch(
        "app.ingestion.pipeline.split_text",
        return_value=["Updated research content with new information."],
    ), patch(
        "app.ingestion.pipeline.generate_embedding",
        return_value=[0.3, 0.2, 0.1],
    ) as mock_embedding:

        second_result = pipeline.ingest_document(str(sample_document))

    assert second_result["skipped"] is False
    assert second_result["version"] == 2
    assert second_result["embeddings_generated"] == 1
    mock_embedding.assert_called_once()

    metadata = vector_store.get_document_metadata("research.txt")

    assert metadata["version"] == 2
    assert metadata["file_hash"]


def test_document_metadata_contains_file_information(
    isolated_store,
    sample_document,
):
    with patch(
        "app.ingestion.pipeline.extract_text",
        return_value="Research content.",
    ), patch(
        "app.ingestion.pipeline.split_text",
        return_value=["Research content."],
    ), patch(
        "app.ingestion.pipeline.generate_embedding",
        return_value=[0.1, 0.2, 0.3],
    ):
        pipeline.ingest_document(str(sample_document))

    metadata = vector_store.get_document_metadata("research.txt")

    assert metadata["source"] == "research.txt"
    assert metadata["file_hash"]
    assert metadata["file_size"] == sample_document.stat().st_size
    assert metadata["modified_at"] > 0
    assert metadata["ingested_at"]
    assert metadata["chunk_count"] == 1
    assert metadata["version"] == 1


def test_ingestion_rejects_missing_document(tmp_path):
    missing_file = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        pipeline.ingest_document(str(missing_file))
