
from unittest.mock import patch

from app.llm.rag import answer_question


def test_answer_question_returns_research_answer():
    mock_results = [
        {
            "text": (
                "The fine-tuned ResNet-50 achieved "
                "89.96 percent test accuracy."
            ),
            "source": "sample_research.txt",
            "score": 0.727,
        }
    ]

    with patch(
        "app.llm.rag.retrieve_context",
        return_value=mock_results,
    ), patch(
        "app.llm.rag.generate_response",
        return_value=(
            "The model achieved 89.96% test accuracy "
            "[Source: sample_research.txt]."
        ),
    ):
        result = answer_question(
            "What accuracy did ResNet-50 achieve?"
        )

    assert "89.96%" in result["answer"]
    assert result["sources"][0]["filename"] == "sample_research.txt"


def test_answer_question_handles_no_documents():
    with patch(
        "app.llm.rag.retrieve_context",
        return_value=[],
    ):
        result = answer_question(
            "What accuracy did ResNet-50 achieve?"
        )

    assert "could not find relevant information" in result["answer"].lower()
    assert result["sources"] == []


def test_answer_question_rejects_empty_question():
    import pytest

    with pytest.raises(ValueError):
        answer_question("   ")
