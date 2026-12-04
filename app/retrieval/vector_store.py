import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import numpy as np


DB_PATH = Path("data/vector_store.sqlite3")
LEGACY_STORE_PATH = Path("data/vector_store.json")


@contextmanager
def _connection():
    """Open and safely close a SQLite connection."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(str(DB_PATH))

    try:
        with connection:
            yield connection
    finally:
        connection.close()


def _initialize_store() -> None:
    """Create the database schema and migrate legacy JSON once."""

    with _connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                text TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                embedding TEXT NOT NULL,
                UNIQUE(source, chunk_index)
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS store_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)

        migration = connection.execute(
            "SELECT value FROM store_metadata "
            "WHERE key = 'legacy_json_migrated'"
        ).fetchone()

        if migration is not None:
            return

        if LEGACY_STORE_PATH.exists():
            records = json.loads(
                LEGACY_STORE_PATH.read_text(encoding="utf-8")
            )

            if not isinstance(records, list):
                raise ValueError("Legacy vector store must contain a list.")

            for record in records:
                embedding = record["embedding"]

                if not isinstance(embedding, list):
                    raise ValueError("Invalid legacy embedding.")

                connection.execute(
                    """
                    INSERT OR REPLACE INTO document_chunks
                    (source, text, chunk_index, embedding)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        record["source"],
                        record["text"],
                        record["chunk_index"],
                        json.dumps(embedding),
                    ),
                )

        connection.execute(
            """
            INSERT INTO store_metadata (key, value)
            VALUES ('legacy_json_migrated', 'true')
            """
        )


def save_chunks(chunks: list[dict]) -> None:
    """Save chunks, replacing previously indexed versions of each source."""

    if not chunks:
        return

    for chunk in chunks:
        if not all(
            key in chunk
            for key in ("source", "text", "chunk_index", "embedding")
        ):
            raise ValueError("Chunk is missing required fields.")

        if not isinstance(chunk["embedding"], list):
            raise ValueError("Embedding must be a list.")

    _initialize_store()

    sources = list({chunk["source"] for chunk in chunks})

    with _connection() as connection:
        placeholders = ",".join("?" for _ in sources)

        connection.execute(
            f"DELETE FROM document_chunks WHERE source IN ({placeholders})",
            sources,
        )

        connection.executemany(
            """
            INSERT INTO document_chunks
            (source, text, chunk_index, embedding)
            VALUES (?, ?, ?, ?)
            """,
            [
                (
                    chunk["source"],
                    chunk["text"],
                    chunk["chunk_index"],
                    json.dumps(chunk["embedding"]),
                )
                for chunk in chunks
            ],
        )


def list_documents() -> list[dict]:
    """Return indexed documents and their chunk counts."""

    _initialize_store()

    with _connection() as connection:
        rows = connection.execute(
            """
            SELECT source, COUNT(*)
            FROM document_chunks
            GROUP BY source
            ORDER BY source
            """
        ).fetchall()

    return [
        {"filename": source, "chunks": count}
        for source, count in rows
    ]


def delete_document(filename: str) -> dict:
    """Delete all indexed chunks belonging to a document."""

    if not filename.strip():
        raise ValueError("Filename cannot be empty.")

    _initialize_store()

    with _connection() as connection:
        cursor = connection.execute(
            "DELETE FROM document_chunks WHERE source = ?",
            (filename,),
        )

        deleted_chunks = cursor.rowcount

    if deleted_chunks == 0:
        return {
            "filename": filename,
            "deleted_chunks": 0,
            "message": "Document not found.",
        }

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

    query = np.asarray(query_embedding, dtype=float)
    query_norm = np.linalg.norm(query)

    if query_norm == 0:
        raise ValueError("Query embedding cannot be zero.")

    _initialize_store()

    with _connection() as connection:
        records = connection.execute(
            """
            SELECT text, source, embedding
            FROM document_chunks
            """
        ).fetchall()

    results = []

    for text, source, embedding_json in records:
        vector = np.asarray(
            json.loads(embedding_json),
            dtype=float,
        )

        if vector.shape != query.shape:
            raise ValueError("Embedding dimensions do not match.")

        vector_norm = np.linalg.norm(vector)

        if vector_norm == 0:
            continue

        similarity = float(
            np.dot(query, vector) / (query_norm * vector_norm)
        )

        results.append({
            "text": text,
            "source": source,
            "score": similarity,
        })

    return sorted(
        results,
        key=lambda item: item["score"],
        reverse=True,
    )[:top_k]
