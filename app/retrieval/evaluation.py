
def precision_at_k(
    retrieved: list,
    relevant: set,
    k: int = 5,
) -> float:
    """Calculate the proportion of relevant results in the top K."""

    _validate_inputs(retrieved, relevant, k)

    if not retrieved:
        return 0.0

    top_results = retrieved[:k]

    relevant_count = sum(
        1 for item in top_results if item in relevant
    )

    return relevant_count / len(top_results)


def recall_at_k(
    retrieved: list,
    relevant: set,
    k: int = 5,
) -> float:
    """Calculate the proportion of known relevant results retrieved."""

    _validate_inputs(retrieved, relevant, k)

    if not relevant:
        return 0.0

    top_results = retrieved[:k]

    relevant_count = sum(
        1 for item in top_results if item in relevant
    )

    return relevant_count / len(relevant)


def mean_reciprocal_rank(
    retrieved: list,
    relevant: set,
) -> float:
    """Calculate the reciprocal rank of the first relevant result."""

    if not isinstance(retrieved, list):
        raise ValueError("Retrieved results must be a list.")

    if not isinstance(relevant, set):
        raise ValueError("Relevant results must be a set.")

    if not relevant or not retrieved:
        return 0.0

    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank

    return 0.0


def evaluate_retrieval(
    retrieved: list,
    relevant: set,
    k: int = 5,
) -> dict:
    """Calculate Precision@K, Recall@K, and MRR together."""

    return {
        "precision_at_k": precision_at_k(
            retrieved,
            relevant,
            k,
        ),
        "recall_at_k": recall_at_k(
            retrieved,
            relevant,
            k,
        ),
        "mrr": mean_reciprocal_rank(
            retrieved,
            relevant,
        ),
    }


def _validate_inputs(
    retrieved: list,
    relevant: set,
    k: int,
) -> None:
    """Validate retrieval evaluation inputs."""

    if not isinstance(retrieved, list):
        raise ValueError("Retrieved results must be a list.")

    if not isinstance(relevant, set):
        raise ValueError("Relevant results must be a set.")

    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")
