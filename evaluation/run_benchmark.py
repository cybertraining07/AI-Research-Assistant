
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from app.retrieval import vector_store
from app.retrieval.evaluation import evaluate_retrieval
from app.retrieval.search import retrieve_context

from evaluation.benchmark_dataset import BENCHMARK_DATASET


CHUNKS = [
    {
        "source": "python_research.txt",
        "text": "Python is widely used for machine learning and AI development.",
        "embedding": [1.0, 0.0],
        "chunk_index": 0,
    },
    {
        "source": "machine_learning.txt",
        "text": "Machine learning uses algorithms to learn patterns from data.",
        "embedding": [0.9, 0.1],
        "chunk_index": 0,
    },
    {
        "source": "neural_networks.txt",
        "text": "Neural networks are used for classification and prediction.",
        "embedding": [0.0, 1.0],
        "chunk_index": 0,
    },
    {
        "source": "deep_learning.txt",
        "text": "Deep learning uses multiple layers of neural networks.",
        "embedding": [0.1, 0.9],
        "chunk_index": 0,
    },
    {
        "source": "network_security.txt",
        "text": "Network security improves through monitoring and access controls.",
        "embedding": [-1.0, 0.0],
        "chunk_index": 0,
    },
    {
        "source": "cybersecurity.txt",
        "text": "Cybersecurity protects systems against unauthorized access.",
        "embedding": [-0.9, 0.1],
        "chunk_index": 0,
    },
    {
        "source": "data_cleaning.txt",
        "text": "Data cleaning removes duplicates and corrects missing values.",
        "embedding": [0.0, -1.0],
        "chunk_index": 0,
    },
    {
        "source": "data_analysis.txt",
        "text": "Data analysis uses clean datasets to identify useful insights.",
        "embedding": [0.1, -0.9],
        "chunk_index": 0,
    },
    {
        "source": "unrelated.txt",
        "text": "Gardening requires soil, water, sunlight, and patience.",
        "embedding": [0.5, 0.5],
        "chunk_index": 0,
    },
]


QUERY_EMBEDDINGS = {
    "How does Python support machine learning?": [1.0, 0.0],
    "What are neural networks used for?": [0.0, 1.0],
    "How can network security be improved?": [-1.0, 0.0],
    "How does data cleaning improve data analysis?": [0.0, -1.0],
}


def run_benchmark():
    """Evaluate retrieval strategies against known relevant chunks."""

    original_db_path = vector_store.DB_PATH
    original_legacy_path = vector_store.LEGACY_STORE_PATH

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)

            vector_store.DB_PATH = temp_path / "benchmark.sqlite3"
            vector_store.LEGACY_STORE_PATH = temp_path / "legacy.json"

            vector_store.save_chunks(CHUNKS)

            strategies = {
                "semantic": {
                    "mode": "semantic",
                    "rerank": False,
                },
                "keyword": {
                    "mode": "keyword",
                    "rerank": False,
                },
                "hybrid": {
                    "mode": "hybrid",
                    "rerank": False,
                },
                "hybrid_reranked": {
                    "mode": "hybrid",
                    "rerank": True,
                },
            }

            totals = {
                name: {
                    "precision_at_3": 0.0,
                    "recall_at_3": 0.0,
                    "mrr": 0.0,
                }
                for name in strategies
            }

            detailed_results = []

            for benchmark in BENCHMARK_DATASET:
                question = benchmark["question"]
                keyword_query = benchmark["keyword_query"]
                relevant = benchmark["relevant"]

                query_embeddings = QUERY_EMBEDDINGS[question]

                print(f"\nQuestion: {question}")

                for name, options in strategies.items():

                    # Semantic retrieval uses the full question.
                    # Keyword retrieval uses the concise keyword query.
                    retrieval_query = (
                        keyword_query
                        if options["mode"] == "keyword"
                        else question
                    )

                    # Hybrid retrieval needs the full question for
                    # semantic search and concise terms for keyword search.
                    if options["mode"] == "hybrid":
                        with patch(
                            "app.retrieval.search.generate_embedding",
                            return_value=query_embeddings,
                        ):
                            with patch(
                                "app.retrieval.search.search_chunks_by_keyword"
                            ) as keyword_search:
                                from app.retrieval.vector_store import (
                                    search_chunks_by_keyword,
                                )

                                keyword_search.side_effect = (
                                    lambda query, **kwargs:
                                    search_chunks_by_keyword(
                                        keyword_query,
                                        **kwargs,
                                    )
                                )

                                results = retrieve_context(
                                    question=question,
                                    top_k=3,
                                    **options,
                                )

                    else:
                        with patch(
                            "app.retrieval.search.generate_embedding",
                            return_value=query_embeddings,
                        ):
                            results = retrieve_context(
                                question=retrieval_query,
                                top_k=3,
                                **options,
                            )

                    retrieved_ids = [
                        (item["source"], item["chunk_index"])
                        for item in results
                    ]

                    metrics = evaluate_retrieval(
                        retrieved_ids,
                        relevant,
                        k=3,
                    )

                    totals[name]["precision_at_3"] += (
                        metrics["precision_at_k"]
                    )
                    totals[name]["recall_at_3"] += (
                        metrics["recall_at_k"]
                    )
                    totals[name]["mrr"] += metrics["mrr"]

                    detailed_results.append(
                        {
                            "question": question,
                            "keyword_query": keyword_query,
                            "strategy": name,
                            "retrieved": [
                                {
                                    "source": item["source"],
                                    "chunk_index": item["chunk_index"],
                                }
                                for item in results
                            ],
                            "metrics": {
                                "precision_at_3": metrics["precision_at_k"],
                                "recall_at_3": metrics["recall_at_k"],
                                "mrr": metrics["mrr"],
                            },
                        }
                    )

                    print(f"  {name}:")
                    print(f"    Retrieved: {retrieved_ids}")
                    print(
                        f"    Precision@3: "
                        f"{metrics['precision_at_k']:.3f}"
                    )
                    print(
                        f"    Recall@3: "
                        f"{metrics['recall_at_k']:.3f}"
                    )
                    print(f"    MRR: {metrics['mrr']:.3f}")

            query_count = len(BENCHMARK_DATASET)

            for metrics in totals.values():
                for metric in metrics:
                    metrics[metric] /= query_count

            print("\n" + "=" * 65)
            print("AVERAGE RETRIEVAL BENCHMARK RESULTS")
            print("=" * 65)

            for name, metrics in totals.items():
                print(f"\n{name}")
                print(
                    f"  Precision@3: {metrics['precision_at_3']:.3f}"
                )
                print(
                    f"  Recall@3:    {metrics['recall_at_3']:.3f}"
                )
                print(f"  MRR:         {metrics['mrr']:.3f}")

            output = {
                "dataset_size": query_count,
                "document_chunks": len(CHUNKS),
                "metrics": totals,
                "details": detailed_results,
            }

            output_path = Path("evaluation") / "benchmark_results.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)

            output_path.write_text(
                json.dumps(output, indent=4),
                encoding="utf-8",
            )

            print(f"\nResults saved to: {output_path}")

    finally:
        vector_store.DB_PATH = original_db_path
        vector_store.LEGACY_STORE_PATH = original_legacy_path


if __name__ == "__main__":
    run_benchmark()
