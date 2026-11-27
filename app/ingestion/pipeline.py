
from pathlib import Path

from app.ingestion.document_loader import extract_text
from app.ingestion.text_splitter import split_text
from app.retrieval.embeddings import generate_embedding
from app.retrieval.vector_store import save_chunks


def ingest_document(file_path: str) -> dict:
    """Extract, split, embed, and store a document."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {file_path}")

    text = extract_text(str(path))
    chunks = split_text(text, chunk_size=500, overlap=50)

    if not chunks:
        raise ValueError("Document contains no readable text.")

    records = []

    for index, chunk in enumerate(chunks):
        embedding = generate_embedding(chunk)

        records.append({
            "text": chunk,
            "source": path.name,
            "chunk_index": index,
            "embedding": embedding,
        })

    save_chunks(records)

    return {
        "filename": path.name,
        "chunks_created": len(records),
        "embeddings_generated": len(records),
    }
