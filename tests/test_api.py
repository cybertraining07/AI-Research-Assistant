
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import main as api


@pytest.fixture
def client():
    return TestClient(api.app)


@pytest.fixture
def sample_document():
    return {
        "filename": "research.txt",
        "file_hash": "abc123",
        "file_size": 1024,
        "modified_at": 1733300000.0,
        "chunk_count": 3,
        "version": 1,
    }


# =====================================================
# HEALTH CHECK
# =====================================================

def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["application"] == "AI Research Assistant"


# =====================================================
# DOCUMENT LISTING
# =====================================================

def test_list_documents_returns_metadata(
    client,
    monkeypatch,
    sample_document,
):
    monkeypatch.setattr(
        api,
        "list_documents_with_metadata",
        lambda: [sample_document],
    )

    response = client.get("/documents")

    assert response.status_code == 200
    assert response.json()["total_documents"] == 1
    assert response.json()["documents"][0]["filename"] == "research.txt"


def test_list_documents_returns_empty_list(client, monkeypatch):
    monkeypatch.setattr(
        api,
        "list_documents_with_metadata",
        lambda: [],
    )

    response = client.get("/documents")

    assert response.status_code == 200
    assert response.json()["total_documents"] == 0
    assert response.json()["documents"] == []


# =====================================================
# INDIVIDUAL DOCUMENT DETAILS
# =====================================================

def test_get_document_details(
    client,
    monkeypatch,
    sample_document,
):
    monkeypatch.setattr(
        api,
        "list_documents_with_metadata",
        lambda: [sample_document],
    )

    response = client.get("/documents/research.txt")

    assert response.status_code == 200
    assert response.json()["document"]["filename"] == "research.txt"
    assert response.json()["document"]["version"] == 1


def test_get_missing_document_returns_404(client, monkeypatch):
    monkeypatch.setattr(
        api,
        "list_documents_with_metadata",
        lambda: [],
    )

    response = client.get("/documents/missing.txt")

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Document not found in the vector store."
    )


def test_validate_filename_rejects_path_traversal():
    with pytest.raises(HTTPException) as exc_info:
        api.validate_filename("../secret.txt")

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Invalid document filename."


# =====================================================
# DOCUMENT RE-INGESTION
# =====================================================

def test_reingest_changed_document(
    client,
    monkeypatch,
    tmp_path,
):
    upload_dir = tmp_path / "documents"
    upload_dir.mkdir()

    document_path = upload_dir / "research.txt"
    document_path.write_text("Updated research content")

    monkeypatch.setattr(api, "UPLOAD_DIR", upload_dir)

    ingestion_result = {
        "chunks_created": 4,
        "embeddings_generated": 4,
        "skipped": False,
        "version": 2,
    }

    monkeypatch.setattr(
        api,
        "ingest_document",
        lambda file_path: ingestion_result,
    )

    response = client.post(
        "/documents/research.txt/reingest"
    )

    assert response.status_code == 200
    assert response.json()["filename"] == "research.txt"
    assert response.json()["chunks_created"] == 4
    assert response.json()["embeddings_generated"] == 4
    assert response.json()["skipped"] is False
    assert response.json()["version"] == 2


def test_reingest_unchanged_document(
    client,
    monkeypatch,
    tmp_path,
):
    upload_dir = tmp_path / "documents"
    upload_dir.mkdir()

    (upload_dir / "research.txt").write_text("Existing content")

    monkeypatch.setattr(api, "UPLOAD_DIR", upload_dir)

    monkeypatch.setattr(
        api,
        "ingest_document",
        lambda file_path: {
            "chunks_created": 3,
            "embeddings_generated": 0,
            "skipped": True,
            "reason": "Document unchanged",
            "version": 1,
        },
    )

    response = client.post(
        "/documents/research.txt/reingest"
    )

    assert response.status_code == 200
    assert response.json()["skipped"] is True
    assert response.json()["embeddings_generated"] == 0
    assert response.json()["reason"] == "Document unchanged"


def test_reingest_missing_original_file(
    client,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path)

    response = client.post(
        "/documents/missing.txt/reingest"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Original uploaded document not found."
    )


def test_reingest_value_error(
    client,
    monkeypatch,
    tmp_path,
):
    upload_dir = tmp_path / "documents"
    upload_dir.mkdir()

    (upload_dir / "research.txt").write_text("Content")

    monkeypatch.setattr(api, "UPLOAD_DIR", upload_dir)

    def fail_ingestion(file_path):
        raise ValueError("No readable text.")

    monkeypatch.setattr(api, "ingest_document", fail_ingestion)

    response = client.post(
        "/documents/research.txt/reingest"
    )

    assert response.status_code == 400
    assert "No readable text." in response.json()["detail"]


def test_reingest_runtime_error(
    client,
    monkeypatch,
    tmp_path,
):
    upload_dir = tmp_path / "documents"
    upload_dir.mkdir()

    (upload_dir / "research.txt").write_text("Content")

    monkeypatch.setattr(api, "UPLOAD_DIR", upload_dir)

    def fail_ingestion(file_path):
        raise RuntimeError("Embedding service unavailable.")

    monkeypatch.setattr(api, "ingest_document", fail_ingestion)

    response = client.post(
        "/documents/research.txt/reingest"
    )

    assert response.status_code == 503
    assert "Embedding service unavailable." in response.json()["detail"]


# =====================================================
# DOCUMENT UPLOAD
# =====================================================

def test_upload_text_document(
    client,
    monkeypatch,
    tmp_path,
):
    upload_dir = tmp_path / "documents"

    monkeypatch.setattr(api, "UPLOAD_DIR", upload_dir)

    monkeypatch.setattr(
        api,
        "extract_text",
        lambda file_path: "This is sample research content.",
    )

    monkeypatch.setattr(
        api,
        "ingest_document",
        lambda file_path: {
            "chunks_created": 2,
            "embeddings_generated": 2,
            "skipped": False,
            "version": 1,
        },
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "research.txt",
                b"This is sample research content.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["chunks_created"] == 2
    assert result["embeddings_generated"] == 2
    assert result["skipped"] is False
    assert result["version"] == 1
    assert result["characters_extracted"] == len(
        "This is sample research content."
    )

    saved_files = list(upload_dir.iterdir())

    assert len(saved_files) == 1
    assert saved_files[0].suffix == ".txt"


def test_upload_rejects_unsupported_file(client):
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "research.docx",
                b"Unsupported document",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Only PDF and TXT files are supported."
    )


def test_upload_rejects_empty_file(client):
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "empty.txt",
                b"",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "The uploaded file is empty."
    )


# =====================================================
# DOCUMENT DELETION
# =====================================================

def test_delete_document(
    client,
    monkeypatch,
    tmp_path,
):
    upload_dir = tmp_path / "documents"
    upload_dir.mkdir()

    original_file = upload_dir / "research.txt"
    original_file.write_text("Research content")

    monkeypatch.setattr(api, "UPLOAD_DIR", upload_dir)

    monkeypatch.setattr(
        api,
        "list_documents",
        lambda: [{"filename": "research.txt"}],
    )

    monkeypatch.setattr(
        api,
        "delete_document",
        lambda filename: {"deleted_chunks": 3},
    )

    response = client.delete("/documents/research.txt")

    assert response.status_code == 200
    assert response.json()["filename"] == "research.txt"
    assert response.json()["deleted_chunks"] == 3
    assert response.json()["original_file_deleted"] is True
    assert not original_file.exists()


def test_delete_missing_document(client, monkeypatch):
    monkeypatch.setattr(
        api,
        "list_documents",
        lambda: [],
    )

    response = client.delete("/documents/missing.txt")

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Document not found in the vector store."
    )

def test_document_search_endpoint_returns_results(client, monkeypatch):
    from app.api import main

    expected = {
        "documents": [
            {
                "filename": "research.pdf",
                "chunks": 5,
                "version": 1,
            }
        ],
        "total": 1,
        "page": 1,
        "page_size": 10,
        "total_pages": 1,
    }

    def fake_search_documents(**kwargs):
        assert kwargs["search"] == "research"
        return expected

    monkeypatch.setattr(
        main,
        "search_documents",
        fake_search_documents,
    )

    response = client.get(
        "/documents/search",
        params={"q": "research"},
    )

    assert response.status_code == 200
    assert response.json() == expected


def test_document_search_endpoint_passes_filters(client, monkeypatch):
    from app.api import main

    captured = {}

    def fake_search_documents(**kwargs):
        captured.update(kwargs)
        return {
            "documents": [],
            "total": 0,
            "page": kwargs["page"],
            "page_size": kwargs["page_size"],
            "total_pages": 0,
        }

    monkeypatch.setattr(
        main,
        "search_documents",
        fake_search_documents,
    )

    response = client.get(
        "/documents/search",
        params={
            "q": "report",
            "version": 2,
            "ingested_after": "2026-01-01",
            "ingested_before": "2026-12-31",
            "sort_by": "file_size",
            "sort_order": "desc",
            "page": 2,
            "page_size": 5,
        },
    )

    assert response.status_code == 200
    assert captured["search"] == "report"
    assert captured["version"] == 2
    assert captured["ingested_after"] == "2026-01-01"
    assert captured["ingested_before"].startswith("2026-12-31T23:59:59")
    assert captured["sort_by"] == "file_size"
    assert captured["sort_order"] == "desc"
    assert captured["page"] == 2
    assert captured["page_size"] == 5


def test_document_search_endpoint_rejects_invalid_page(client):
    response = client.get(
        "/documents/search",
        params={"page": 0},
    )

    assert response.status_code == 422


def test_document_search_endpoint_rejects_invalid_page_size(client):
    response = client.get(
        "/documents/search",
        params={"page_size": 101},
    )

    assert response.status_code == 422


def test_document_search_endpoint_rejects_invalid_sort(client):
    response = client.get(
        "/documents/search",
        params={"sort_by": "invalid"},
    )

    assert response.status_code == 422


def test_document_search_endpoint_rejects_invalid_date(client):
    response = client.get(
        "/documents/search",
        params={"ingested_after": "not-a-date"},
    )

    assert response.status_code == 422


def test_document_search_endpoint_rejects_reversed_dates(client):
    response = client.get(
        "/documents/search",
        params={
            "ingested_after": "2026-12-31",
            "ingested_before": "2026-01-01",
        },
    )

    assert response.status_code == 400
