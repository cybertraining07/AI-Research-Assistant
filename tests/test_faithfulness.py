
import pytest
from unittest.mock import patch

from app.llm.faithfulness import (
    _extract_json,
    evaluate_faithfulness,
)
def test_faithfulness_score():
    accuracy_response = """
    {
        "claims": [
            {
                "claim": "Accuracy was 89.96 percent.",
                "verdict": "supported",
                "evidence_quote": "Accuracy was 89.96 percent.",
                "reason": "Confirmed by the evidence."
            }
        ]
    }
    """

    training_response = """
    {
        "claims": [
            {
                "claim": "Training took 10 hours.",
                "verdict": "uncertain",
                "evidence_quote": "",
                "reason": "The evidence does not provide training duration."
            }
        ]
    }
    """

    passages = [
        {
            "source": "sample_research.txt",
            "text": "Accuracy was 89.96 percent."
        }
    ]

    with patch(
        "app.llm.faithfulness.generate_response",
        side_effect=[
            accuracy_response,
            training_response,
        ],
    ):
        result = evaluate_faithfulness(
            "Accuracy was 89.96 percent. Training took 10 hours.",
            passages,
        )

    assert result["faithfulness_score"] == 0.5
    assert result["total_claims"] == 2
    assert result["supported_claims"] == 1
    assert result["uncertain_claims"] == 1
    assert result["unsupported_claims"] == 0

def test_extract_json():
    response = '{"claims": []}'
    assert _extract_json(response) == {"claims": []}


def test_extract_json_with_markdown_fence():
    response = """```json
{"claims": []}
```"""
    assert _extract_json(response) == {"claims": []}


def test_empty_answer_is_rejected():
    with pytest.raises(ValueError):
        evaluate_faithfulness(
            "",
            [{"source": "test.txt", "text": "Evidence"}],
        )


def test_empty_passages_are_rejected():
    with pytest.raises(ValueError):
        evaluate_faithfulness(
            "Some answer.",
            [],
        )


def test_invalid_verdict_is_rejected():
    response = """
    {
        "claims": [
            {
                "claim": "Some claim.",
                "verdict": "maybe",
                "evidence_quote": "",
                "reason": "Unrecognized verdict."
            }
        ]
    }
    """

    with patch(
        "app.llm.faithfulness.generate_response",
        return_value=response,
    ):
        with pytest.raises(ValueError):
            evaluate_faithfulness(
                "Some claim.",
                [{"source": "test.txt", "text": "Evidence"}],
            )
