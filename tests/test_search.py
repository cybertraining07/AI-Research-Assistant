
import pytest
from unittest.mock import patch

from app.retrieval import vector_store
from app.retrieval.search import (
    reciprocal_rank_fusion,
    retrieve_context,
)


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


# Keyword search tests

def test_keyword_search_finds_matching_terms(isolated_store):
    vector_store.save_chunks([
        make_chunk(
            "python_research.txt",
            "Python is widely used for machine learning.",
            [0.1, 0.2],
        ),
        make_chunk(
            "security_research.txt",
            "Network security requires careful monitoring.",
            [0.2, 0.3],
        ),
    ])

    results = vector_store.search_chunks_by_keyword("Python")

    assert len(results) == 1
    assert results[0]["source"] == "python_research.txt"


def test_keyword_search_is_case_insensitive(isolated_store):
    vector_store.save_chunks([
        make_chunk(
            "python_research.txt",
            "PYTHON supports data science.",
            [0.1, 0.2],
        ),
    ])

    results = vector_store.search_chunks_by_keyword("python")

    assert len(results) == 1
    assert results[0]["source"] == "python_research.txt"


def test_keyword_search_supports_partial_matches(isolated_store):
    vector_store.save_chunks([
        make_chunk(
            "machine_learning.txt",
            "Machine learning models learn from data.",
            [0.1, 0.2],
        ),
    ])

    results = vector_store.search_chunks_by_keyword("learn")

    assert len(results) == 1
    assert results[0]["source"] == "machine_learning.txt"


def test_keyword_search_returns_empty_for_no_matches(isolated_store):
    vector_store.save_chunks([
        make_chunk(
            "python_research.txt",
            "Python is a programming language.",
            [0.1, 0.2],
        ),
    ])

    results = vector_store.search_chunks_by_keyword("quantum")

    assert results == []


def test_keyword_search_rejects_empty_query(isolated_store):
    with pytest.raises(ValueError, match="empty"):
        vector_store.search_chunks_by_keyword("")


def test_keyword_search_respects_top_k(isolated_store):
    vector_store.save_chunks([
        make_chunk("doc1.txt", "Python machine learning", [0.1, 0.2]),
        make_chunk("doc2.txt", "Python data science", [0.2, 0.3]),
        make_chunk("doc3.txt", "Python neural networks", [0.3, 0.4]),
    ])

    results = vector_store.search_chunks_by_keyword("Python", top_k=2)

    assert len(results) == 2


def test_keyword_search_rejects_invalid_top_k(isolated_store):
    with pytest.raises(ValueError, match="top_k"):
        vector_store.search_chunks_by_keyword("Python", top_k=0)


# Reciprocal Rank Fusion tests

def test_rrf_combines_semantic_and_keyword_results():
    semantic_results = [
        {
            "source": "doc_a.txt",
            "text": "Python machine learning",
            "chunk_index": 0,
            "score": 0.9,
        },
        {
            "source": "doc_b.txt",
            "text": "Neural networks",
            "chunk_index": 0,
            "score": 0.8,
        },
    ]

    keyword_results = [
        {
            "source": "doc_a.txt",
            "text": "Python machine learning",
            "chunk_index": 0,
            "score": 3,
        },
        {
            "source": "doc_b.txt",
            "text": "Neural networks",
            "chunk_index": 0,
            "score": 2,
        },
    ]

    results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
    )

    assert len(results) == 2
    assert results[0]["source"] == "doc_a.txt"
    assert results[1]["source"] == "doc_b.txt"
    assert results[0]["score"] > results[1]["score"]


def test_rrf_keeps_results_found_by_only_one_search():
    semantic_results = [
        {
            "source": "semantic.txt",
            "text": "Semantic result",
            "chunk_index": 0,
            "score": 0.9,
        },
    ]

    keyword_results = [
        {
            "source": "keyword.txt",
            "text": "Keyword result",
            "chunk_index": 0,
            "score": 2,
        },
    ]

    results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
    )

    assert len(results) == 2

    assert {item["source"] for item in results} == {
        "semantic.txt",
        "keyword.txt",
    }


def test_rrf_returns_empty_when_both_searches_are_empty():
    results = reciprocal_rank_fusion([], [])

    assert results == []


# Retrieval mode tests

def test_retrieve_context_uses_semantic_search_by_default():
    expected = [
        {"source": "semantic.txt", "text": "Semantic result", "score": 0.9}
    ]

    with patch(
        "app.retrieval.search.generate_embedding",
        return_value=[0.1, 0.2],
    ), patch(
        "app.retrieval.search.search_chunks",
        return_value=expected,
    ) as mock_search:

        results = retrieve_context("Python research")

    assert results == expected
    mock_search.assert_called_once_with(
        query_embedding=[0.1, 0.2],
        top_k=3,
    )


def test_retrieve_context_supports_keyword_mode():
    expected = [
        {"source": "keyword.txt", "text": "Python research", "score": 2}
    ]

    with patch(
        "app.retrieval.search.search_chunks_by_keyword",
        return_value=expected,
    ) as mock_search:

        results = retrieve_context(
            "Python research",
            mode="keyword",
        )

    assert results == expected
    mock_search.assert_called_once_with(
        query="Python research",
        top_k=3,
    )


def test_retrieve_context_supports_hybrid_mode():
    semantic_results = [
        {
            "source": "shared.txt",
            "text": "Python research",
            "chunk_index": 0,
            "score": 0.9,
        },
    ]

    keyword_results = [
        {
            "source": "shared.txt",
            "text": "Python research",
            "chunk_index": 0,
            "score": 2,
        },
    ]

    with patch(
        "app.retrieval.search.generate_embedding",
        return_value=[0.1, 0.2],
    ), patch(
        "app.retrieval.search.search_chunks",
        return_value=semantic_results,
    ) as mock_semantic, patch(
        "app.retrieval.search.search_chunks_by_keyword",
        return_value=keyword_results,
    ) as mock_keyword:

        results = retrieve_context(
            "Python research",
            top_k=3,
            mode="hybrid",
        )

    assert len(results) == 1
    assert results[0]["source"] == "shared.txt"
    assert results[0]["rrf_score"] > 0

    mock_semantic.assert_called_once_with(
        query_embedding=[0.1, 0.2],
        top_k=6,
    )

    mock_keyword.assert_called_once_with(
        query="Python research",
        top_k=6,
    )


def test_retrieve_context_rejects_empty_question():
    with pytest.raises(ValueError, match="empty"):
        retrieve_context("")


def test_retrieve_context_rejects_invalid_mode():
    with pytest.raises(ValueError, match="mode"):
        retrieve_context("Python research", mode="invalid")


def test_retrieve_context_rejects_invalid_top_k():
    with pytest.raises(ValueError, match="top_k"):
        retrieve_context("Python research", top_k=0)

# Metadata-aware keyword search tests

def test_keyword_search_filters_by_filename(isolated_store):
    vector_store.save_document(
        chunks=[
            make_chunk(
                "research_report.txt",
                "Python machine learning research",
                [0.1, 0.2],
            )
        ],
        file_hash="hash1",
        file_size=100,
        modified_at=1700000000.0,
    )

    vector_store.save_document(
        chunks=[
            make_chunk(
                "security_report.txt",
                "Python cybersecurity research",
                [0.2, 0.3],
            )
        ],
        file_hash="hash2",
        file_size=200,
        modified_at=1700000000.0,
    )

    results = vector_store.search_chunks_by_keyword(
        "Python",
        search="research_report",
    )

    assert len(results) == 1
    assert results[0]["source"] == "research_report.txt"


def test_keyword_search_filters_by_version(isolated_store):
    vector_store.save_document(
        chunks=[
            make_chunk(
                "research.txt",
                "Python original research",
                [0.1, 0.2],
            )
        ],
        file_hash="hash1",
        file_size=100,
        modified_at=1700000000.0,
    )

    vector_store.save_document(
        chunks=[
            make_chunk(
                "research.txt",
                "Python updated research",
                [0.2, 0.3],
            )
        ],
        file_hash="hash2",
        file_size=120,
        modified_at=1700000100.0,
    )

    results = vector_store.search_chunks_by_keyword(
        "Python",
        version=2,
    )

    assert len(results) == 1
    assert results[0]["text"] == "Python updated research"


def test_keyword_search_filters_by_ingestion_date(isolated_store):
    vector_store.save_document(
        chunks=[
            make_chunk(
                "research.txt",
                "Python research document",
                [0.1, 0.2],
            )
        ],
        file_hash="hash1",
        file_size=100,
        modified_at=1700000000.0,
    )

    results = vector_store.search_chunks_by_keyword(
        "Python",
        ingested_after="9999-01-01T00:00:00+00:00",
    )

    assert results == []


def test_keyword_search_combines_metadata_filters(isolated_store):
    vector_store.save_document(
        chunks=[
            make_chunk(
                "research.txt",
                "Python research document",
                [0.1, 0.2],
            )
        ],
        file_hash="hash1",
        file_size=100,
        modified_at=1700000000.0,
    )

    results = vector_store.search_chunks_by_keyword(
        "Python",
        search="research",
        version=1,
        ingested_after="2000-01-01T00:00:00+00:00",
    )

    assert len(results) == 1
    assert results[0]["source"] == "research.txt"


def test_keyword_search_rejects_nonexistent_version(isolated_store):
    vector_store.save_document(
        chunks=[
            make_chunk(
                "research.txt",
                "Python research document",
                [0.1, 0.2],
            )
        ],
        file_hash="hash1",
        file_size=100,
        modified_at=1700000000.0,
    )

    results = vector_store.search_chunks_by_keyword(
        "Python",
        version=5,
    )

    assert results == []

# Metadata-aware semantic search tests

def test_semantic_search_filters_by_filename(isolated_store):
    vector_store.save_document(
        chunks=[
            make_chunk(
                "research_report.txt",
                "Python machine learning research",
                [1.0, 0.0],
            )
        ],
        file_hash="hash1",
        file_size=100,
        modified_at=1700000000.0,
    )

    vector_store.save_document(
        chunks=[
            make_chunk(
                "security_report.txt",
                "Python cybersecurity research",
                [0.0, 1.0],
            )
        ],
        file_hash="hash2",
        file_size=200,
        modified_at=1700000000.0,
    )

    results = vector_store.search_chunks(
        query_embedding=[1.0, 0.0],
        search="research_report",
    )

    assert len(results) == 1
    assert results[0]["source"] == "research_report.txt"


def test_semantic_search_filters_by_version(isolated_store):
    vector_store.save_document(
        chunks=[
            make_chunk(
                "research.txt",
                "Python original research",
                [1.0, 0.0],
            )
        ],
        file_hash="hash1",
        file_size=100,
        modified_at=1700000000.0,
    )

    vector_store.save_document(
        chunks=[
            make_chunk(
                "research.txt",
                "Python updated research",
                [0.0, 1.0],
            )
        ],
        file_hash="hash2",
        file_size=120,
        modified_at=1700000100.0,
    )

    results = vector_store.search_chunks(
        query_embedding=[0.0, 1.0],
        version=2,
    )

    assert len(results) == 1
    assert results[0]["text"] == "Python updated research"


def test_semantic_search_filters_by_ingestion_date(isolated_store):
    vector_store.save_document(
        chunks=[
            make_chunk(
                "research.txt",
                "Python research document",
                [1.0, 0.0],
            )
        ],
        file_hash="hash1",
        file_size=100,
        modified_at=1700000000.0,
    )

    results = vector_store.search_chunks(
        query_embedding=[1.0, 0.0],
        ingested_after="9999-01-01T00:00:00+00:00",
    )

    assert results == []


def test_semantic_search_combines_metadata_filters(isolated_store):
    vector_store.save_document(
        chunks=[
            make_chunk(
                "research.txt",
                "Python research document",
                [1.0, 0.0],
            )
        ],
        file_hash="hash1",
        file_size=100,
        modified_at=1700000000.0,
    )

    results = vector_store.search_chunks(
        query_embedding=[1.0, 0.0],
        search="research",
        version=1,
        ingested_after="2000-01-01T00:00:00+00:00",
    )

    assert len(results) == 1
    assert results[0]["source"] == "research.txt"


def test_semantic_search_returns_empty_for_nonexistent_version(
    isolated_store,
):
    vector_store.save_document(
        chunks=[
            make_chunk(
                "research.txt",
                "Python research document",
                [1.0, 0.0],
            )
        ],
        file_hash="hash1",
        file_size=100,
        modified_at=1700000000.0,
    )

    results = vector_store.search_chunks(
        query_embedding=[1.0, 0.0],
        version=5,
    )

    assert results == []

# Metadata filter forwarding tests

def test_semantic_retrieval_forwards_metadata_filters():
    with patch(
        "app.retrieval.search.generate_embedding",
        return_value=[0.1, 0.2],
    ), patch(
        "app.retrieval.search.search_chunks",
        return_value=[],
    ) as mock_search:

        retrieve_context(
            question="machine learning",
            mode="semantic",
            search="research",
            version=2,
            ingested_after="2026-01-01T00:00:00+00:00",
            ingested_before="2026-12-31T23:59:59+00:00",
        )

    mock_search.assert_called_once_with(
        query_embedding=[0.1, 0.2],
        top_k=3,
        search="research",
        version=2,
        ingested_after="2026-01-01T00:00:00+00:00",
        ingested_before="2026-12-31T23:59:59+00:00",
    )


def test_keyword_retrieval_forwards_metadata_filters():
    with patch(
        "app.retrieval.search.search_chunks_by_keyword",
        return_value=[],
    ) as mock_search:

        retrieve_context(
            question="machine learning",
            mode="keyword",
            search="research",
            version=2,
            ingested_after="2026-01-01T00:00:00+00:00",
            ingested_before="2026-12-31T23:59:59+00:00",
        )

    mock_search.assert_called_once_with(
        query="machine learning",
        top_k=3,
        search="research",
        version=2,
        ingested_after="2026-01-01T00:00:00+00:00",
        ingested_before="2026-12-31T23:59:59+00:00",
    )


def test_hybrid_retrieval_forwards_same_metadata_filters():
    with patch(
        "app.retrieval.search.generate_embedding",
        return_value=[0.1, 0.2],
    ), patch(
        "app.retrieval.search.search_chunks",
        return_value=[],
    ) as mock_semantic, patch(
        "app.retrieval.search.search_chunks_by_keyword",
        return_value=[],
    ) as mock_keyword:

        retrieve_context(
            question="machine learning",
            mode="hybrid",
            search="research",
            version=2,
            ingested_after="2026-01-01T00:00:00+00:00",
            ingested_before="2026-12-31T23:59:59+00:00",
        )

    expected_filters = {
        "search": "research",
        "version": 2,
        "ingested_after": "2026-01-01T00:00:00+00:00",
        "ingested_before": "2026-12-31T23:59:59+00:00",
    }

    mock_semantic.assert_called_once_with(
        query_embedding=[0.1, 0.2],
        top_k=6,
        **expected_filters,
    )

    mock_keyword.assert_called_once_with(
        query="machine learning",
        top_k=6,
        **expected_filters,
    )


def test_retrieval_rejects_invalid_version():
    with pytest.raises(ValueError, match="version must be at least 1"):
        retrieve_context(
            question="machine learning",
            version=0,
        )


def test_retrieval_rejects_boolean_version():
    with pytest.raises(ValueError, match="version must be at least 1"):
        retrieve_context(
            question="machine learning",
            version=True,
        )


def test_semantic_retrieval_supports_reranking(monkeypatch):
    from app.retrieval import search

    results = [
        {
            "text": "Python programming language",
            "source": "python.txt",
            "chunk_index": 0,
        },
        {
            "text": "Machine learning models",
            "source": "ml.txt",
            "chunk_index": 0,
        },
    ]

    monkeypatch.setattr(
        search,
        "generate_embedding",
        lambda question: [0.1, 0.2],
    )

    monkeypatch.setattr(
        search,
        "search_chunks",
        lambda **kwargs: results,
    )

    monkeypatch.setattr(
        search,
        "rerank_results",
        lambda question, candidates: [
            {**candidates[1], "rerank_score": 0.9},
            {**candidates[0], "rerank_score": 0.2},
        ],
    )

    retrieved = search.retrieve_context(
        "Python programming",
        mode="semantic",
        rerank=True,
    )

    assert retrieved[0]["source"] == "ml.txt"
    assert retrieved[0]["rerank_score"] == 0.9


def test_keyword_retrieval_supports_reranking(monkeypatch):
    from app.retrieval import search

    results = [
        {
            "text": "Python programming language",
            "source": "python.txt",
            "chunk_index": 0,
        },
        {
            "text": "Machine learning models",
            "source": "ml.txt",
            "chunk_index": 0,
        },
    ]

    monkeypatch.setattr(
        search,
        "search_chunks_by_keyword",
        lambda **kwargs: results,
    )

    monkeypatch.setattr(
        search,
        "rerank_results",
        lambda question, candidates: [
            {**candidates[1], "rerank_score": 0.9},
            {**candidates[0], "rerank_score": 0.2},
        ],
    )

    retrieved = search.retrieve_context(
        "Python programming",
        mode="keyword",
        rerank=True,
    )

    assert retrieved[0]["source"] == "ml.txt"


def test_hybrid_retrieval_reranks_fused_results(monkeypatch):
    from app.retrieval import search

    semantic_results = [
        {
            "text": "Python programming language",
            "source": "python.txt",
            "chunk_index": 0,
        }
    ]

    keyword_results = [
        {
            "text": "Machine learning models",
            "source": "ml.txt",
            "chunk_index": 0,
        }
    ]

    rerank_called = []

    monkeypatch.setattr(
        search,
        "generate_embedding",
        lambda question: [0.1, 0.2],
    )

    monkeypatch.setattr(
        search,
        "search_chunks",
        lambda **kwargs: semantic_results,
    )

    monkeypatch.setattr(
        search,
        "search_chunks_by_keyword",
        lambda **kwargs: keyword_results,
    )

    def fake_rerank(question, candidates):
        rerank_called.append(question)

        assert len(candidates) == 2

        return sorted(
            candidates,
            key=lambda item: item["source"],
            reverse=True,
        )

    monkeypatch.setattr(
        search,
        "rerank_results",
        fake_rerank,
    )

    retrieved = search.retrieve_context(
        "Python programming",
        mode="hybrid",
        rerank=True,
    )

    assert rerank_called == ["Python programming"]
    assert len(retrieved) == 2
    assert retrieved[0]["source"] == "python.txt"


def test_reranking_must_be_boolean():
    from app.retrieval.search import retrieve_context

    with pytest.raises(ValueError, match="rerank must be a boolean"):
        retrieve_context(
            "Python programming",
            rerank="yes",
        )


def test_reranking_is_disabled_by_default(monkeypatch):
    from app.retrieval import search

    results = [
        {
            "text": "Python programming language",
            "source": "python.txt",
            "chunk_index": 0,
        }
    ]

    monkeypatch.setattr(
        search,
        "generate_embedding",
        lambda question: [0.1, 0.2],
    )

    monkeypatch.setattr(
        search,
        "search_chunks",
        lambda **kwargs: results,
    )

    def unexpected_rerank(*args, **kwargs):
        raise AssertionError("Reranker should not be called.")

    monkeypatch.setattr(
        search,
        "rerank_results",
        unexpected_rerank,
    )

    retrieved = search.retrieve_context(
        "Python programming",
        mode="semantic",
    )

    assert retrieved == results
