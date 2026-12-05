
from collections import defaultdict

from app.retrieval.embeddings import generate_embedding
from app.retrieval.reranker import rerank_results
from app.retrieval.vector_store import search_chunks
from app.retrieval.vector_store import search_chunks_by_keyword


def reciprocal_rank_fusion(
    *result_lists,
    k: int = 60,
) -> list[dict]:
    """Combine ranked search results using Reciprocal Rank Fusion."""

    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")

    fused_results = {}
    scores = defaultdict(float)

    for result_list in result_lists:
        for rank, result in enumerate(result_list, start=1):
            key = (
                result["source"],
                result["chunk_index"],
            )

            scores[key] += 1.0 / (k + rank)

            if key not in fused_results:
                fused_results[key] = result.copy()

    results = []

    for key, result in fused_results.items():
        fused_result = result.copy()
        fused_result["score"] = scores[key]
        fused_result["similarity"] = scores[key]
        fused_result["rrf_score"] = scores[key]
        results.append(fused_result)

    results.sort(
        key=lambda item: item["rrf_score"],
        reverse=True,
    )

    return results


def retrieve_context(
    question: str,
    top_k: int = 3,
    mode: str = "semantic",
    search: str = None,
    version: int = None,
    ingested_after: str = None,
    ingested_before: str = None,
    rerank: bool = False,
) -> list[dict]:
    """
    Retrieve relevant document chunks using semantic, keyword,
    or hybrid search with optional metadata filters and reranking.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    if mode not in {"semantic", "keyword", "hybrid"}:
        raise ValueError("mode must be semantic, keyword, or hybrid.")

    if not isinstance(rerank, bool):
        raise ValueError("rerank must be a boolean.")

    if version is not None and (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version < 1
    ):
        raise ValueError("version must be at least 1.")

    metadata_filters = {
        "search": search,
        "version": version,
        "ingested_after": ingested_after,
        "ingested_before": ingested_before,
    }

    metadata_filters = {
        key: value
        for key, value in metadata_filters.items()
        if value is not None
    }

    if mode == "keyword":
        results = search_chunks_by_keyword(
            query=question,
            top_k=top_k * 2 if rerank else top_k,
            **metadata_filters,
        )

        if rerank:
            return rerank_results(question, results)[:top_k]

        return results

    query_embedding = generate_embedding(question)

    if mode == "semantic":
        results = search_chunks(
            query_embedding=query_embedding,
            top_k=top_k * 2 if rerank else top_k,
            **metadata_filters,
        )

        if rerank:
            return rerank_results(question, results)[:top_k]

        return results

    semantic_results = search_chunks(
        query_embedding=query_embedding,
        top_k=top_k * 2,
        **metadata_filters,
    )

    keyword_results = search_chunks_by_keyword(
        query=question,
        top_k=top_k * 2,
        **metadata_filters,
    )

    fused_results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
    )

    if rerank:
        fused_results = rerank_results(question, fused_results)

    return fused_results[:top_k]
