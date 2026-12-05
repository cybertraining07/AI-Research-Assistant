
import pytest

from app.retrieval.reranker import rerank_results


def test_rerank_results_prioritizes_relevant_chunks():
    results = [
        {
            "text": "Python is a programming language.",
            "source": "python.txt",
            "chunk_index": 0,
            "rrf_score": 0.04,
        },
        {
            "text": (
                "Machine learning models use training data "
                "to make predictions."
            ),
            "source": "ml.txt",
            "chunk_index": 0,
            "rrf_score": 0.03,
        },
        {
            "text": (
                "Python programming supports machine learning "
                "and data analysis."
            ),
            "source": "relevant.txt",
            "chunk_index": 0,
            "rrf_score": 0.02,
        },
    ]

    reranked = rerank_results(
        "Python programming machine learning",
        results,
    )

    assert reranked[0]["source"] == "relevant.txt"
    assert "rerank_score" in reranked[0]


def test_rerank_preserves_original_fields_and_rrf_score():
    results = [
        {
            "text": "Python is useful for data analysis.",
            "source": "data.txt",
            "chunk_index": 2,
            "rrf_score": 0.05,
        }
    ]

    reranked = rerank_results("Python data analysis", results)

    assert reranked[0]["rrf_score"] == 0.05
    assert reranked[0]["source"] == "data.txt"
    assert reranked[0]["chunk_index"] == 2
    assert "rerank_score" in reranked[0]


def test_rerank_does_not_modify_original_results():
    results = [
        {
            "text": "Python programming language.",
            "source": "python.txt",
            "chunk_index": 0,
        }
    ]

    original = results[0].copy()

    rerank_results("Python programming", results)

    assert results[0] == original


def test_rerank_returns_empty_list_for_empty_results():
    assert rerank_results("Python programming", []) == []


@pytest.mark.parametrize(
    "question",
    ["", "   ", None, 123],
)
def test_rerank_rejects_invalid_question(question):
    with pytest.raises(ValueError):
        rerank_results(question, [])


def test_rerank_rejects_non_list_results():
    with pytest.raises(ValueError):
        rerank_results("Python", {})


def test_rerank_rejects_invalid_result():
    with pytest.raises(ValueError):
        rerank_results("Python", ["invalid"])


def test_rerank_rejects_missing_text():
    with pytest.raises(ValueError):
        rerank_results(
            "Python",
            [{"source": "python.txt"}],
        )


def test_rerank_rejects_non_string_text():
    with pytest.raises(ValueError):
        rerank_results(
            "Python",
            [{"text": 123}],
        )


def test_rerank_rejects_question_without_searchable_terms():
    with pytest.raises(ValueError):
        rerank_results(
            "!!!",
            [{"text": "Python programming"}],
        )


def test_rerank_handles_empty_document_text():
    results = [
        {"text": "", "source": "empty.txt"},
        {"text": "Python programming language", "source": "python.txt"},
    ]

    reranked = rerank_results("Python programming", results)

    assert reranked[0]["source"] == "python.txt"
    assert reranked[1]["rerank_score"] == 0.0


def test_rerank_adds_exact_phrase_bonus():
    results = [
        {"text": "Python programming language"},
        {"text": "Programming language using Python"},
    ]

    reranked = rerank_results("Python programming", results)

    assert reranked[0]["rerank_score"] > 0
