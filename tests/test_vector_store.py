import json

import pytest

from app.retrieval import vector_store


@pytest.fixture
def isolated_store(tmp_path, monkeypatch):
    database_path = tmp_path / "vector_store.sqlite3"
    legacy_path = tmp_path / "vector_store.json"

    monkeypatch.setattr(vector_store, "DB_PATH", database_path)
    monkeypatch.setattr(vector_store, "LEGACY_STORE_PATH", legacy_path)

    return database_path, legacy_path


def make_chunk(source, text, embedding, index=0):
    return {
        "source": source,
        "text": text,
        "embedding": embedding,
        "chunk_index": index,
    }


def test_migrates_legacy_json_records(isolated_store):
    database_path, legacy_path = isolated_store

    original = [
        make_chunk(
            "research.txt",
            "SQLite migration test",
            [0.1, 0.2, 0.3],
        )
    ]

    legacy_path.write_text(
        json.dumps(original),
        encoding="utf-8",
    )

    documents = vector_store.list_documents()

    assert documents == [
        {"filename": "research.txt", "chunks": 1}
    ]
    assert database_path.exists()

    results = vector_store.search_chunks(
        [0.1, 0.2, 0.3],
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["text"] == "SQLite migration test"
    assert results[0]["source"] == "research.txt"
    assert results[0]["score"] == pytest.approx(1.0)


def test_legacy_migration_runs_only_once(isolated_store):
    _, legacy_path = isolated_store

    original = [
        make_chunk(
            "research.txt",
            "Original document",
            [1.0, 0.0],
        )
    ]

    legacy_path.write_text(
        json.dumps(original),
        encoding="utf-8",
    )

    vector_store.list_documents()

    vector_store.delete_document("research.txt")

    # Simulate the legacy file still containing the old record.
    legacy_path.write_text(
        json.dumps(original),
        encoding="utf-8",
    )

    assert vector_store.list_documents() == []


def test_save_chunks_replaces_document_chunks(isolated_store):
    vector_store.save_chunks([
        make_chunk("first.txt", "Old content", [1.0, 0.0]),
        make_chunk("second.txt", "Keep this content", [0.0, 1.0]),
    ])

    vector_store.save_chunks([
        make_chunk("first.txt", "Updated content", [0.8, 0.2]),
    ])

    results = vector_store.search_chunks(
        [0.8, 0.2],
        top_k=5,
    )

    assert len(results) == 2
    assert any(item["text"] == "Updated content" for item in results)
    assert any(item["text"] == "Keep this content" for item in results)
    assert not any(item["text"] == "Old content" for item in results)


def test_list_documents_returns_chunk_counts(isolated_store):
    vector_store.save_chunks([
        make_chunk("first.txt", "Chunk one", [1.0, 0.0], 0),
        make_chunk("first.txt", "Chunk two", [0.9, 0.1], 1),
        make_chunk("second.txt", "Another document", [0.0, 1.0]),
    ])

    assert vector_store.list_documents() == [
        {"filename": "first.txt", "chunks": 2},
        {"filename": "second.txt", "chunks": 1},
    ]


def test_delete_document_removes_all_chunks(isolated_store):
    vector_store.save_chunks([
        make_chunk("first.txt", "Chunk one", [1.0, 0.0], 0),
        make_chunk("first.txt", "Chunk two", [0.9, 0.1], 1),
    ])

    result = vector_store.delete_document("first.txt")

    assert result["deleted_chunks"] == 2
    assert vector_store.list_documents() == []


def test_delete_missing_document(isolated_store):
    result = vector_store.delete_document("missing.txt")

    assert result["deleted_chunks"] == 0
    assert result["message"] == "Document not found."


def test_search_returns_results_by_similarity(isolated_store):
    vector_store.save_chunks([
        make_chunk("first.txt", "Less relevant", [0.0, 1.0]),
        make_chunk("second.txt", "Most relevant", [1.0, 0.0]),
    ])

    results = vector_store.search_chunks(
        [1.0, 0.0],
        top_k=2,
    )

    assert results[0]["text"] == "Most relevant"
    assert results[0]["score"] > results[1]["score"]


def test_search_rejects_nonpositive_top_k(isolated_store):
    with pytest.raises(ValueError, match="top_k"):
        vector_store.search_chunks([1.0, 0.0], top_k=0)


def test_search_rejects_zero_query_embedding(isolated_store):
    vector_store.save_chunks([
        make_chunk("first.txt", "Example", [1.0, 0.0]),
    ])

    with pytest.raises(ValueError, match="zero"):
        vector_store.search_chunks([0.0, 0.0])


def test_search_rejects_mismatched_dimensions(isolated_store):
    vector_store.save_chunks([
        make_chunk("first.txt", "Example", [1.0, 0.0]),
    ])

    with pytest.raises(ValueError, match="dimensions"):
        vector_store.search_chunks([1.0, 0.0, 0.0])
def test_list_documents_with_metadata_returns_full_metadata(
    isolated_store,
):
    vector_store.save_document(
        chunks=[
            make_chunk(
                "research.txt",
                "Research content",
                [0.1, 0.2, 0.3],
            )
        ],
        file_hash="abc123",
        file_size=1024,
        modified_at=1700000000.0,
    )

    documents = vector_store.list_documents_with_metadata()

    assert len(documents) == 1

    document = documents[0]

    assert document["filename"] == "research.txt"
    assert document["chunks"] == 1
    assert document["file_hash"] == "abc123"
    assert document["file_size"] == 1024
    assert document["modified_at"] == 1700000000.0
    assert document["ingested_at"]
    assert document["version"] == 1


def test_list_documents_with_metadata_handles_legacy_documents(
    isolated_store,
):
    vector_store.save_chunks([
        make_chunk(
            "legacy.txt",
            "Legacy document content",
            [0.1, 0.2, 0.3],
        )
    ])

    documents = vector_store.list_documents_with_metadata()

    assert len(documents) == 1
    assert documents[0]["filename"] == "legacy.txt"
    assert documents[0]["chunks"] == 1
    assert documents[0]["file_hash"] is None
    assert documents[0]["file_size"] is None
    assert documents[0]["version"] is None

def test_search_documents_finds_filename_case_insensitively(
    isolated_store,
):
    vector_store.save_document(
        chunks=[
            make_chunk("Research_Report.pdf", "Research content", [1.0, 0.0])
        ],
        file_hash="hash1",
        file_size=1024,
        modified_at=1700000000.0,
    )

    result = vector_store.search_documents(search="research")

    assert result["total"] == 1
    assert result["documents"][0]["filename"] == "Research_Report.pdf"


def test_search_documents_supports_pagination(isolated_store):
    for index in range(3):
        vector_store.save_document(
            chunks=[
                make_chunk(
                    f"document_{index}.txt",
                    f"Content {index}",
                    [1.0, 0.0],
                )
            ],
            file_hash=f"hash{index}",
            file_size=100 + index,
            modified_at=1700000000.0 + index,
        )

    result = vector_store.search_documents(
        page=1,
        page_size=2,
        sort_by="filename",
        sort_order="asc",
    )

    assert result["total"] == 3
    assert result["page"] == 1
    assert result["page_size"] == 2
    assert result["total_pages"] == 2
    assert len(result["documents"]) == 2


def test_search_documents_filters_by_version(isolated_store):
    vector_store.save_document(
        chunks=[
            make_chunk("versioned.txt", "Original content", [1.0, 0.0])
        ],
        file_hash="hash1",
        file_size=100,
        modified_at=1700000000.0,
    )

    result = vector_store.search_documents(version=1)

    assert result["total"] == 1
    assert result["documents"][0]["version"] == 1

    empty_result = vector_store.search_documents(version=2)

    assert empty_result["total"] == 0


def test_search_documents_rejects_invalid_page(isolated_store):
    with pytest.raises(ValueError, match="page"):
        vector_store.search_documents(page=0)


def test_search_documents_rejects_invalid_page_size(isolated_store):
    with pytest.raises(ValueError, match="page_size"):
        vector_store.search_documents(page_size=101)


def test_search_documents_rejects_invalid_sort_field(isolated_store):
    with pytest.raises(ValueError, match="sort field"):
        vector_store.search_documents(sort_by="invalid_column")


def test_search_documents_rejects_invalid_sort_order(isolated_store):
    with pytest.raises(ValueError, match="sort_order"):
        vector_store.search_documents(sort_order="sideways")
