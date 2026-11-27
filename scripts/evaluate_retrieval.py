
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.search import retrieve_context

DATASET_PATH = Path("data/evaluation_questions.json")
TOP_K = 3


def evaluate_retrieval():
    """Evaluate retrieval precision, recall, hit rate, and ranking."""

    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    if not dataset:
        print("Evaluation dataset is empty.")
        return

    precision_at_1_scores = []
    precision_at_3_scores = []
    recall_at_3_scores = []
    reciprocal_ranks = []

    print("\nRAG RETRIEVAL EVALUATION")
    print("=" * 70)

    for index, item in enumerate(dataset, start=1):

        question = item["question"]
        expected_source = item["expected_source"]

        results = retrieve_context(
            question,
            top_k=TOP_K,
        )

        retrieved_sources = [
            result["source"] for result in results
        ]

        # Relevant chunks belong to the expected source.
        relevant_count = sum(
            source == expected_source
            for source in retrieved_sources
        )

        # Precision@1
        precision_at_1 = (
            int(
                bool(retrieved_sources)
                and retrieved_sources[0] == expected_source
            )
        )

        # Precision@3
        precision_at_3 = (
            relevant_count / min(TOP_K, len(results))
            if results else 0.0
        )

        # Recall@3:
        # There is one annotated relevant source per question.
        recall_at_3 = float(
            expected_source in retrieved_sources
        )

        # Mean Reciprocal Rank contribution.
        reciprocal_rank = 0.0

        for rank, source in enumerate(
            retrieved_sources,
            start=1,
        ):
            if source == expected_source:
                reciprocal_rank = 1.0 / rank
                break

        precision_at_1_scores.append(precision_at_1)
        precision_at_3_scores.append(precision_at_3)
        recall_at_3_scores.append(recall_at_3)
        reciprocal_ranks.append(reciprocal_rank)

        print(f"\nTest {index}: {question}")
        print(f"Expected source: {expected_source}")
        print(f"Retrieved sources: {retrieved_sources}")

        print(
            f"Precision@1: {precision_at_1:.4f}"
        )

        print(
            f"Precision@3: {precision_at_3:.4f}"
        )

        print(
            f"Recall@3: {recall_at_3:.4f}"
        )

        print(
            f"Reciprocal Rank: {reciprocal_rank:.4f}"
        )

    total = len(dataset)

    mean_precision_at_1 = (
        sum(precision_at_1_scores) / total
    )

    mean_precision_at_3 = (
        sum(precision_at_3_scores) / total
    )

    mean_recall_at_3 = (
        sum(recall_at_3_scores) / total
    )

    mean_reciprocal_rank = (
        sum(reciprocal_ranks) / total
    )

    print("\n" + "=" * 70)
    print("AGGREGATE RETRIEVAL RESULTS")
    print("=" * 70)

    print(
        f"Precision@1: {mean_precision_at_1:.2%}"
    )

    print(
        f"Precision@3: {mean_precision_at_3:.2%}"
    )

    print(
        f"Recall@3: {mean_recall_at_3:.2%}"
    )

    print(
        f"Mean Reciprocal Rank (MRR): "
        f"{mean_reciprocal_rank:.4f}"
    )

    print(f"Total evaluation questions: {total}")


if __name__ == "__main__":
    evaluate_retrieval()
