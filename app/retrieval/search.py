
from app.retrieval.embeddings import generate_embedding
from app.retrieval.vector_store import search_chunks


def retrieve_context(
    question: str,
    top_k: int = 3,
) -> list[dict]:
    """Retrieve the most relevant document chunks."""

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    query_embedding = generate_embedding(question)

    return search_chunks(
        query_embedding=query_embedding,
        top_k=top_k,
    )
