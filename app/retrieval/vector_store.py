
import json
from pathlib import Path

import numpy as np


STORE_PATH = Path("data/vector_store.json")


def _load_records() -> list[dict]:
    """Load stored document chunks."""
    if not STORE_PATH.exists():
        return []

    return json.loads(STORE_PATH.read_text(encoding="utf-8"))


def _save_records(records: list[dict]) -> None:
    """Persist all document chunks."""
    STORE_PATH.parent.mkdir(parents=True, exist_ok=True)

    STORE_PATH.write_text(
        json.dumps(records, ensure_ascii=False),
        encoding="utf-8",
    )


def save_chunks(chunks: list[dict]) -> None:
    """Save chunks, replacing previously indexed versions of each source."""

    if not chunks:
        return

    sources = {chunk["source"] for chunk in chunks}

    existing = _load_records()

    # Remove old chunks belonging to documents being re-indexed.
    remaining = [
        record
        for record in existing
        if record["source"] not in sources
    ]

    # Add the newly generated chunks.
    remaining.extend(chunks)

    _save_records(remaining)

def list_documents() -> list[dict]:
    """Return indexed documents and their chunk counts."""
    records = _load_records()
    documents = {}

    for record in records:
        source = record["source"]

        if source not in documents:
            documents[source] = 0

        documents[source] += 1

    return [
        {
            "filename": filename,
            "chunks": count,
        }
        for filename, count in sorted(documents.items())
    ]


def delete_document(filename: str) -> dict:
    """Delete all indexed chunks belonging to a document."""
    if not filename.strip():
        raise ValueError("Filename cannot be empty.")

    records = _load_records()

    remaining = [
        record
        for record in records
        if record["source"] != filename
    ]

    deleted_chunks = len(records) - len(remaining)

    if deleted_chunks == 0:
        return {
            "filename": filename,
            "deleted_chunks": 0,
            "message": "Document not found.",
        }

    _save_records(remaining)

    return {
        "filename": filename,
        "deleted_chunks": deleted_chunks,
        "message": "Document deleted successfully.",
    }


def search_chunks(
    query_embedding: list[float],
    top_k: int = 3,
) -> list[dict]:
    """Return the most semantically similar stored chunks."""
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    records = _load_records()

    if not records:
        return []

    query = np.asarray(query_embedding, dtype=float)
    query_norm = np.linalg.norm(query)

    if query_norm == 0:
        raise ValueError("Query embedding cannot be zero.")

    results = []

    for record in records:
        vector = np.asarray(record["embedding"], dtype=float)

        if vector.shape != query.shape:
            raise ValueError("Embedding dimensions do not match.")

        vector_norm = np.linalg.norm(vector)

        if vector_norm == 0:
            continue

        similarity = float(
            np.dot(query, vector) / (query_norm * vector_norm)
        )

        results.append({
            "text": record["text"],
            "source": record["source"],
            "score": similarity,
        })

    return sorted(
        results,
        key=lambda item: item["score"],
        reverse=True,
    )[:top_k]
