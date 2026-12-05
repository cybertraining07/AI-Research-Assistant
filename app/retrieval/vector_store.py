
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


DB_PATH = Path("data/vector_store.sqlite3")
LEGACY_STORE_PATH = Path("data/vector_store.json")


@contextmanager
def _connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _initialize_store():
    with _connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                text TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                embedding TEXT NOT NULL
            )
            """
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS store_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS document_metadata (
                source TEXT PRIMARY KEY,
                file_hash TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                modified_at REAL NOT NULL,
                ingested_at TEXT NOT NULL,
                chunk_count INTEGER NOT NULL,
                version INTEGER NOT NULL DEFAULT 1
            )
            """
        )

        migration = connection.execute(
            "SELECT value FROM store_metadata WHERE key = ?",
            ("legacy_json_migrated",),
        ).fetchone()

        if migration is None:
            if LEGACY_STORE_PATH.exists():
                with LEGACY_STORE_PATH.open("r", encoding="utf-8") as file:
                    legacy_chunks = json.load(file)

                for chunk in legacy_chunks:
                    connection.execute(
                        """
                        INSERT INTO document_chunks
                        (source, text, chunk_index, embedding)
                        VALUES (?, ?, ?, ?)
                        """,
                        (
                            chunk["source"],
                            chunk["text"],
                            chunk["chunk_index"],
                            json.dumps(chunk["embedding"]),
                        ),
                    )

            connection.execute(
                """
                INSERT INTO store_metadata (key, value)
                VALUES (?, ?)
                """,
                ("legacy_json_migrated", "true"),
            )


def _validate_chunks(chunks):
    if not chunks:
        raise ValueError("No chunks were provided.")

    for chunk in chunks:
        required = ("source", "text", "chunk_index", "embedding")

        for field in required:
            if field not in chunk:
                raise ValueError(
                    f"Chunk is missing required field: {field}"
                )

        if not isinstance(chunk["embedding"], list):
            raise ValueError("Chunk embedding must be a list.")

        if not chunk["source"]:
            raise ValueError("Chunk source cannot be empty.")


def save_chunks(chunks):
    """Save chunks while preserving the existing API."""
    _validate_chunks(chunks)
    _initialize_store()

    sources = {chunk["source"] for chunk in chunks}

    with _connection() as connection:
        for source in sources:
            connection.execute(
                "DELETE FROM document_chunks WHERE source = ?",
                (source,),
            )

        for chunk in chunks:
            connection.execute(
                """
                INSERT INTO document_chunks
                (source, text, chunk_index, embedding)
                VALUES (?, ?, ?, ?)
                """,
                (
                    chunk["source"],
                    chunk["text"],
                    chunk["chunk_index"],
                    json.dumps(chunk["embedding"]),
                ),
            )


def get_document_metadata(source):
    """Return document metadata, or None if it does not exist."""
    _initialize_store()

    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM document_metadata WHERE source = ?",
            (source,),
        ).fetchone()

    return dict(row) if row else None


def list_documents_with_metadata():
    """Return indexed documents with their available metadata."""
    _initialize_store()

    with _connection() as connection:
        rows = connection.execute(
            """
            SELECT
                chunks.source,
                COUNT(chunks.source) AS chunk_count,
                metadata.file_hash,
                metadata.file_size,
                metadata.modified_at,
                metadata.ingested_at,
                metadata.version
            FROM document_chunks AS chunks
            LEFT JOIN document_metadata AS metadata
                ON chunks.source = metadata.source
            GROUP BY chunks.source
            ORDER BY chunks.source
            """
        ).fetchall()

    return [
        {
            "filename": row["source"],
            "chunks": row["chunk_count"],
            "file_hash": row["file_hash"],
            "file_size": row["file_size"],
            "modified_at": row["modified_at"],
            "ingested_at": row["ingested_at"],
            "version": row["version"],
        }
        for row in rows
    ]


def save_document(chunks, file_hash, file_size, modified_at):
    """Atomically replace document chunks and update metadata."""
    _validate_chunks(chunks)

    sources = {chunk["source"] for chunk in chunks}

    if len(sources) != 1:
        raise ValueError(
            "All chunks must belong to exactly one document."
        )

    source = next(iter(sources))

    if not file_hash:
        raise ValueError("File hash cannot be empty.")

    if file_size < 0:
        raise ValueError("File size cannot be negative.")

    _initialize_store()

    ingested_at = datetime.now(timezone.utc).isoformat()

    with _connection() as connection:
        previous = connection.execute(
            """
            SELECT file_hash, version
            FROM document_metadata
            WHERE source = ?
            """,
            (source,),
        ).fetchone()

        if previous is None:
            version = 1
        elif previous["file_hash"] == file_hash:
            version = previous["version"]
        else:
            version = previous["version"] + 1

        connection.execute(
            "DELETE FROM document_chunks WHERE source = ?",
            (source,),
        )

        for chunk in chunks:
            connection.execute(
                """
                INSERT INTO document_chunks
                (source, text, chunk_index, embedding)
                VALUES (?, ?, ?, ?)
                """,
                (
                    chunk["source"],
                    chunk["text"],
                    chunk["chunk_index"],
                    json.dumps(chunk["embedding"]),
                ),
            )

        connection.execute(
            """
            INSERT INTO document_metadata (
                source,
                file_hash,
                file_size,
                modified_at,
                ingested_at,
                chunk_count,
                version
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source) DO UPDATE SET
                file_hash = excluded.file_hash,
                file_size = excluded.file_size,
                modified_at = excluded.modified_at,
                ingested_at = excluded.ingested_at,
                chunk_count = excluded.chunk_count,
                version = excluded.version
            """,
            (
                source,
                file_hash,
                file_size,
                modified_at,
                ingested_at,
                len(chunks),
                version,
            ),
        )

    return {
        "source": source,
        "file_hash": file_hash,
        "file_size": file_size,
        "modified_at": modified_at,
        "ingested_at": ingested_at,
        "chunk_count": len(chunks),
        "version": version,
    }


def list_documents():
    """Return document names and chunk counts using the existing API."""
    _initialize_store()

    with _connection() as connection:
        rows = connection.execute(
            """
            SELECT source, COUNT(*) AS chunk_count
            FROM document_chunks
            GROUP BY source
            ORDER BY source
            """
        ).fetchall()

    return [
        {
            "filename": row["source"],
            "chunks": row["chunk_count"],
        }
        for row in rows
    ]


def delete_document(filename):
    """Delete a document's chunks and associated metadata."""
    _initialize_store()

    with _connection() as connection:
        cursor = connection.execute(
            "DELETE FROM document_chunks WHERE source = ?",
            (filename,),
        )

        deleted = cursor.rowcount

        connection.execute(
            "DELETE FROM document_metadata WHERE source = ?",
            (filename,),
        )

    if deleted == 0:
        return {
            "filename": filename,
            "deleted_chunks": 0,
            "message": "Document not found.",
        }

    return {
        "filename": filename,
        "deleted_chunks": deleted,
    }


def search_chunks(
    query_embedding,
    top_k=5,
    search=None,
    version=None,
    ingested_after=None,
    ingested_before=None,
):
    """Search semantically using cosine similarity and metadata filters."""

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    if version is not None and (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version < 1
    ):
        raise ValueError("version must be at least 1.")

    query_vector = np.array(query_embedding, dtype=float)

    if np.linalg.norm(query_vector) == 0:
        raise ValueError("Query embedding cannot be a zero vector.")

    conditions = []
    parameters = []

    if search and search.strip():
        conditions.append("LOWER(chunks.source) LIKE LOWER(?)")
        parameters.append(f"%{search.strip()}%")

    if version is not None:
        conditions.append("metadata.version = ?")
        parameters.append(version)

    if ingested_after:
        conditions.append("metadata.ingested_at >= ?")
        parameters.append(ingested_after)

    if ingested_before:
        conditions.append("metadata.ingested_at <= ?")
        parameters.append(ingested_before)

    where_clause = ""

    if conditions:
        where_clause = "WHERE " + " AND ".join(conditions)

    _initialize_store()

    with _connection() as connection:
        rows = connection.execute(
            f"""
            SELECT
                chunks.source,
                chunks.text,
                chunks.chunk_index,
                chunks.embedding
            FROM document_chunks AS chunks
            LEFT JOIN document_metadata AS metadata
                ON chunks.source = metadata.source
            {where_clause}
            """,
            parameters,
        ).fetchall()

    results = []

    for row in rows:
        embedding = np.array(
            json.loads(row["embedding"]),
            dtype=float,
        )

        if embedding.shape != query_vector.shape:
            raise ValueError(
                "Query and stored embedding dimensions do not match."
            )

        denominator = (
            np.linalg.norm(query_vector) * np.linalg.norm(embedding)
        )

        if denominator == 0:
            score = 0.0
        else:
            score = float(
                np.dot(query_vector, embedding) / denominator
            )

        results.append(
            {
                "source": row["source"],
                "text": row["text"],
                "chunk_index": row["chunk_index"],
                "score": score,
                "similarity": score,
            }
        )

    results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return results[:top_k]


def search_chunks_by_keyword(
    query,
    top_k=5,
    search=None,
    version=None,
    ingested_after=None,
    ingested_before=None,
):
    """Search chunks using keywords and optional document metadata filters."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    if version is not None and (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version < 1
    ):
        raise ValueError("version must be at least 1.")

    terms = query.lower().split()

    conditions = []
    parameters = []

    for term in terms:
        conditions.append("LOWER(chunks.text) LIKE ?")
        parameters.append(f"%{term}%")

    if search and search.strip():
        conditions.append("LOWER(chunks.source) LIKE LOWER(?)")
        parameters.append(f"%{search.strip()}%")

    if version is not None:
        conditions.append("metadata.version = ?")
        parameters.append(version)

    if ingested_after:
        conditions.append("metadata.ingested_at >= ?")
        parameters.append(ingested_after)

    if ingested_before:
        conditions.append("metadata.ingested_at <= ?")
        parameters.append(ingested_before)

    where_clause = " AND ".join(conditions)

    sql = f"""
        SELECT
            chunks.source,
            chunks.text,
            chunks.chunk_index
        FROM document_chunks AS chunks
        LEFT JOIN document_metadata AS metadata
            ON chunks.source = metadata.source
        WHERE {where_clause}
    """

    _initialize_store()

    with _connection() as connection:
        rows = connection.execute(sql, parameters).fetchall()

    results = []

    for row in rows:
        text_lower = row["text"].lower()
        score = sum(text_lower.count(term) for term in terms)

        results.append({
            "source": row["source"],
            "text": row["text"],
            "chunk_index": row["chunk_index"],
            "score": score,
            "keyword_score": score,
        })

    results.sort(key=lambda item: item["score"], reverse=True)

    return results[:top_k]


def search_documents(
    search=None,
    version=None,
    ingested_after=None,
    ingested_before=None,
    sort_by="filename",
    sort_order="asc",
    page=1,
    page_size=10,
):
    """Search, filter, sort, and paginate indexed documents."""

    if page < 1:
        raise ValueError("page must be at least 1.")

    if page_size < 1 or page_size > 100:
        raise ValueError("page_size must be between 1 and 100.")

    if version is not None and version < 1:
        raise ValueError("version must be at least 1.")

    sort_columns = {
        "filename": "chunks.source",
        "file_size": "metadata.file_size",
        "modified_at": "metadata.modified_at",
        "ingested_at": "metadata.ingested_at",
        "chunks": "COUNT(chunks.source)",
        "version": "metadata.version",
    }

    if sort_by not in sort_columns:
        raise ValueError(
            f"Unsupported sort field: {sort_by}"
        )

    sort_order = sort_order.lower()

    if sort_order not in {"asc", "desc"}:
        raise ValueError("sort_order must be 'asc' or 'desc'.")

    conditions = []
    parameters = []

    if search and search.strip():
        conditions.append("LOWER(chunks.source) LIKE LOWER(?)")
        parameters.append(f"%{search.strip()}%")

    if version is not None:
        conditions.append("metadata.version = ?")
        parameters.append(version)

    if ingested_after:
        conditions.append("metadata.ingested_at >= ?")
        parameters.append(ingested_after)

    if ingested_before:
        conditions.append("metadata.ingested_at <= ?")
        parameters.append(ingested_before)

    where_clause = ""

    if conditions:
        where_clause = "WHERE " + " AND ".join(conditions)

    base_query = f"""
        FROM document_chunks AS chunks
        LEFT JOIN document_metadata AS metadata
            ON chunks.source = metadata.source
        {where_clause}
        GROUP BY chunks.source
    """

    _initialize_store()

    with _connection() as connection:
        count_query = f"""
            SELECT COUNT(*)
            FROM (
                SELECT chunks.source
                {base_query}
            ) AS matching_documents
        """

        total = connection.execute(
            count_query,
            parameters,
        ).fetchone()[0]

        offset = (page - 1) * page_size

        results_query = f"""
            SELECT
                chunks.source,
                COUNT(chunks.source) AS chunk_count,
                metadata.file_hash,
                metadata.file_size,
                metadata.modified_at,
                metadata.ingested_at,
                metadata.version
            {base_query}
            ORDER BY {sort_columns[sort_by]} {sort_order.upper()},
                     chunks.source ASC
            LIMIT ? OFFSET ?
        """

        rows = connection.execute(
            results_query,
            parameters + [page_size, offset],
        ).fetchall()

    documents = [
        {
            "filename": row["source"],
            "chunks": row["chunk_count"],
            "file_hash": row["file_hash"],
            "file_size": row["file_size"],
            "modified_at": row["modified_at"],
            "ingested_at": row["ingested_at"],
            "version": row["version"],
        }
        for row in rows
    ]

    total_pages = (
        (total + page_size - 1) // page_size
    )

    return {
        "documents": documents,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }
