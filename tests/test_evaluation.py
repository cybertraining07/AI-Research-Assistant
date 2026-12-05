
import pytest

from app.retrieval.evaluation import (
    evaluate_retrieval,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
)


def test_precision_at_k():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"b", "c"}

    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(
        2 / 3
    )


def test_recall_at_k():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"b", "c", "e"}

    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(
        2 / 3
    )


def test_mean_reciprocal_rank():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"c", "d"}

    assert mean_reciprocal_rank(retrieved, relevant) == pytest.approx(
        1 / 3
    )


def test_mrr_returns_one_for_first_relevant_result():
    assert mean_reciprocal_rank(
        ["a", "b", "c"],
        {"a"},
    ) == 1.0


def test_mrr_returns_zero_when_no_relevant_result_exists():
    assert mean_reciprocal_rank(
        ["a", "b", "c"],
        {"d"},
    ) == 0.0


def test_precision_returns_zero_for_empty_results():
    assert precision_at_k([], {"a"}, k=3) == 0.0


def test_recall_returns_zero_for_empty_relevant_set():
    assert recall_at_k(["a", "b"], set(), k=2) == 0.0


def test_mrr_returns_zero_for_empty_results():
    assert mean_reciprocal_rank([], {"a"}) == 0.0


def test_evaluate_retrieval_returns_all_metrics():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"b", "c", "e"}

    metrics = evaluate_retrieval(
        retrieved,
        relevant,
        k=3,
    )

    assert metrics["precision_at_k"] == pytest.approx(2 / 3)
    assert metrics["recall_at_k"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx(1 / 2)


@pytest.mark.parametrize(
    "k",
    [0, -1, 1.5, True, "5"],
)
def test_precision_rejects_invalid_k(k):
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, k)


@pytest.mark.parametrize(
    "k",
    [0, -1, 1.5, True, "5"],
)
def test_recall_rejects_invalid_k(k):
    with pytest.raises(ValueError):
        recall_at_k(["a"], {"a"}, k)


def test_precision_rejects_invalid_retrieved_type():
    with pytest.raises(ValueError):
        precision_at_k("not-a-list", {"a"}, 3)


def test_precision_rejects_invalid_relevant_type():
    with pytest.raises(ValueError):
        precision_at_k(["a"], ["a"], 3)


def test_mrr_rejects_invalid_retrieved_type():
    with pytest.raises(ValueError):
        mean_reciprocal_rank("not-a-list", {"a"})


def test_mrr_rejects_invalid_relevant_type():
    with pytest.raises(ValueError):
        mean_reciprocal_rank(["a"], ["a"])
