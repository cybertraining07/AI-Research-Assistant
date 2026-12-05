
import math
import re
from collections import Counter


def _tokenize(text: str) -> list[str]:
    """Convert text into lowercase alphanumeric tokens."""

    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def rerank_results(
    question: str,
    results: list[dict],
) -> list[dict]:
    """
    Rerank retrieved chunks using lightweight lexical relevance.

    The score combines:
    - Query term coverage
    - Term frequency
    - Inverse document frequency
    - Exact phrase matching
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(results, list):
        raise ValueError("Results must be a list.")

    if not results:
        return []

    query_tokens = _tokenize(question)

    if not query_tokens:
        raise ValueError("Question must contain searchable terms.")

    query_terms = set(query_tokens)

    document_tokens = []

    for result in results:
        if not isinstance(result, dict):
            raise ValueError("Every result must be a dictionary.")

        text = result.get("text")

        if not isinstance(text, str):
            raise ValueError("Every result must contain text.")

        document_tokens.append(_tokenize(text))

    document_count = len(results)

    document_frequencies = Counter()

    for tokens in document_tokens:
        document_frequencies.update(set(tokens))

    reranked = []

    for result, tokens in zip(results, document_tokens):
        token_counts = Counter(tokens)
        document_length = len(tokens)

        if document_length == 0:
            score = 0.0
        else:
            score = 0.0
            matched_terms = 0

            for term in query_terms:
                frequency = token_counts.get(term, 0)

                if frequency == 0:
                    continue

                matched_terms += 1

                document_frequency = document_frequencies[term]

                inverse_document_frequency = (
                    math.log(
                        1 + (
                            document_count
                            / (1 + document_frequency)
                        )
                    )
                    + 1
                )

                term_frequency = frequency / document_length

                score += (
                    term_frequency
                    * inverse_document_frequency
                )

            coverage = matched_terms / len(query_terms)

            score *= coverage

        normalized_text = " ".join(tokens)
        normalized_question = " ".join(query_tokens)

        if (
            normalized_question
            and normalized_question in normalized_text
        ):
            score *= 1.5

        reranked_result = result.copy()
        reranked_result["rerank_score"] = score

        reranked.append(reranked_result)

    reranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True,
    )

    return reranked
