
import hashlib
from pathlib import Path

from app.ingestion.document_loader import extract_text
from app.ingestion.text_splitter import split_text
from app.retrieval.embeddings import generate_embedding
from app.retrieval.vector_store import (
    get_document_metadata,
    save_document,
)


def ingest_document(file_path: str) -> dict:
    """Ingest a document and skip embedding generation if it is unchanged."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {file_path}")

    # Read the original file and calculate its SHA-256 content hash.
    file_bytes = path.read_bytes()
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    # Capture file information for document metadata.
    file_stat = path.stat()
    file_size = file_stat.st_size
    modified_at = file_stat.st_mtime

    # Check whether this document has already been indexed.
    existing_metadata = get_document_metadata(path.name)

    # If the content has not changed, skip extraction and embedding.
    if (
        existing_metadata is not None
        and existing_metadata["file_hash"] == file_hash
    ):
        return {
            "filename": path.name,
            "chunks_created": existing_metadata["chunk_count"],
            "embeddings_generated": 0,
            "skipped": True,
            "reason": "Document unchanged",
            "version": existing_metadata["version"],
        }

    # Extract and split the document when it is new or has changed.
    text = extract_text(str(path))
    chunks = split_text(text, chunk_size=500, overlap=50)

    if not chunks:
        raise ValueError("Document contains no readable text.")

    records = []

    # Generate embeddings for every chunk.
    for index, chunk in enumerate(chunks):
        embedding = generate_embedding(chunk)

        records.append({
            "text": chunk,
            "source": path.name,
            "chunk_index": index,
            "embedding": embedding,
        })

    # Save chunks and metadata together.
    metadata = save_document(
        chunks=records,
        file_hash=file_hash,
        file_size=file_size,
        modified_at=modified_at,
    )

    return {
        "filename": path.name,
        "chunks_created": len(records),
        "embeddings_generated": len(records),
        "skipped": False,
        "version": metadata["version"],
    }
