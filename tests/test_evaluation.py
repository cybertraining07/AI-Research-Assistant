
import json
from pathlib import Path

from scripts.evaluate_answers import is_abstention


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "evaluation_questions.json"


def test_abstention_detects_missing_information():
    answer = (
        "The provided research passages do not contain "
        "information about the training time."
    )

    assert is_abstention(answer) is True


def test_abstention_detects_insufficient_evidence():
    answer = (
        "I cannot determine this from the available evidence."
    )

    assert is_abstention(answer) is True


def test_abstention_rejects_normal_answer():
    answer = (
        "The fine-tuned ResNet-50 achieved "
        "89.96 percent test accuracy."
    )

    assert is_abstention(answer) is False


def test_evaluation_dataset_contains_answerable_and_unanswerable_questions():
    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    assert len(dataset) >= 5

    assert any(
        item["answerable"] is True
        for item in dataset
    )

    assert any(
        item["answerable"] is False
        for item in dataset
    )


def test_unanswerable_question_has_no_expected_answer():
    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    unanswerable_questions = [
        item
        for item in dataset
        if item["answerable"] is False
    ]

    assert unanswerable_questions

    for item in unanswerable_questions:
        assert item["expected_answer"] == ""
        assert item["expected_source"] == ""
