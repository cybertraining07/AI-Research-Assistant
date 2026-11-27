
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.llm.rag import answer_question


DATASET_PATH = PROJECT_ROOT / "data" / "evaluation_questions.json"


def normalize(text: str) -> str:
    """Normalize text for consistent answer matching."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def is_abstention(answer: str) -> bool:
    """
    Detect whether the assistant acknowledges
    that the available evidence is insufficient.
    """
    phrases = [
        "not provide enough information",
        "not enough information",
        "could not find",
        "cannot determine",
        "unable to determine",
        "does not specify",
        "not specified",
        "no information",
        "insufficient information",
        "do not contain information",
        "does not contain information",
        "do not provide information",
        "not contain information",
        "do not include information",
        "does not include information",
        "not available in the research",
        "not available in the provided",
        "not mentioned in the research",
        "not mentioned in the provided",
        "cannot be determined from",
        "cannot be found in",
        "passages do not contain",
    ]

    normalized_answer = normalize(answer)

    return any(
        phrase in normalized_answer
        for phrase in phrases
    )


def evaluate_answers():
    """Evaluate RAG answer correctness, attribution, and abstention."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    if not dataset:
        raise ValueError("Evaluation dataset is empty.")

    answer_correct = 0
    source_correct = 0
    abstention_correct = 0

    answerable_total = 0
    unanswerable_total = 0

    print("\nRAG ANSWER QUALITY AND FAITHFULNESS EVALUATION")
    print("=" * 75)

    for index, item in enumerate(dataset, start=1):
        question = item["question"]
        expected_answer = item["expected_answer"]
        expected_source = item["expected_source"]
        answerable = item["answerable"]

        print(f"\nTest {index}: {question}")
        print("Generating answer...")

        result = answer_question(question)

        answer = result["answer"]

        sources = [
            source["filename"]
            for source in result["sources"]
        ]

        print(f"Generated answer: {answer}")
        print(f"Retrieved sources: {sources}")

        if answerable:
            answerable_total += 1

            answer_pass = (
                normalize(expected_answer)
                in normalize(answer)
            )

            source_pass = expected_source in sources

            answer_correct += int(answer_pass)
            source_correct += int(source_pass)

            print(f"Expected answer: {expected_answer}")
            print(f"Expected source: {expected_source}")

            print(
                "Answer correctness: "
                f"{'PASS' if answer_pass else 'FAIL'}"
            )

            print(
                "Source attribution: "
                f"{'PASS' if source_pass else 'FAIL'}"
            )

        else:
            unanswerable_total += 1

            abstention_pass = is_abstention(answer)

            abstention_correct += int(abstention_pass)

            print("Expected behavior: Abstain")

            print(
                "Abstention: "
                f"{'PASS' if abstention_pass else 'FAIL'}"
            )

    print("\n" + "=" * 75)
    print("AGGREGATE EVALUATION RESULTS")
    print("=" * 75)

    if answerable_total:
        answer_rate = (
            answer_correct / answerable_total * 100
        )

        source_rate = (
            source_correct / answerable_total * 100
        )

        print(
            f"Answer correctness: "
            f"{answer_correct}/{answerable_total} "
            f"({answer_rate:.2f}%)"
        )

        print(
            f"Source attribution: "
            f"{source_correct}/{answerable_total} "
            f"({source_rate:.2f}%)"
        )

    if unanswerable_total:
        abstention_rate = (
            abstention_correct / unanswerable_total * 100
        )

        print(
            f"Correct abstentions: "
            f"{abstention_correct}/{unanswerable_total} "
            f"({abstention_rate:.2f}%)"
        )

    total_passed = (
        answer_correct
        + source_correct
        + abstention_correct
    )

    total_checks = (
        answerable_total * 2
        + unanswerable_total
    )

    print("-" * 75)
    print(
        f"Total evaluation checks: "
        f"{total_passed}/{total_checks}"
    )


if __name__ == "__main__":
    evaluate_answers()
