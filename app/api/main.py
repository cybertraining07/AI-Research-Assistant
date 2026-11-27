
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException, UploadFile, File

from app.llm.ollama_client import generate_response
from app.llm.rag import answer_question
from app.ingestion.document_loader import extract_text
from app.ingestion.pipeline import ingest_document
from app.retrieval.vector_store import (
    list_documents,
    delete_document,
)
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    AskRequest,
    AskResponse,
)


UPLOAD_DIR = Path("data/documents")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(
    title="AI Research Assistant",
    description="A local LLM-powered research assistant.",
    version="0.3.0",
)


# =====================================================
# HEALTH CHECK
# =====================================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "AI Research Assistant",
    }


# =====================================================
# GENERAL LLM CHAT
# =====================================================

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        answer = generate_response(
            prompt=request.prompt,
            model=request.model,
        )

        return ChatResponse(
            answer=answer,
            model=request.model,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


# =====================================================
# RESEARCH QUESTION ANSWERING
# =====================================================

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        result = answer_question(request.question)

        return AskResponse(
            answer=result["answer"],
            sources=result["sources"],
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc


# =====================================================
# DOCUMENT UPLOAD AND INGESTION
# =====================================================

@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):

    extension = Path(file.filename or "").suffix.lower()

    if extension not in {".pdf", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported.",
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Maximum upload size is 10 MB.",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    filename = f"{uuid4().hex}{extension}"
    file_path = UPLOAD_DIR / filename

    file_path.write_bytes(content)

    try:
        extracted_text = extract_text(str(file_path))

        if not extracted_text.strip():
            raise ValueError(
                "No readable text found in the document."
            )

        ingestion_result = ingest_document(str(file_path))

    except Exception as exc:
        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=400,
            detail=f"Document processing failed: {exc}",
        ) from exc

    return {
        "message": "Document uploaded and indexed successfully.",
        "filename": filename,
        "characters_extracted": len(extracted_text),
        "chunks_created": ingestion_result["chunks_created"],
        "preview": extracted_text[:500],
    }


# =====================================================
# LIST INDEXED DOCUMENTS
# =====================================================

@app.get("/documents")
def get_documents():
    documents = list_documents()

    return {
        "total_documents": len(documents),
        "documents": documents,
    }


# =====================================================
# DELETE DOCUMENT AND ORIGINAL UPLOAD
# =====================================================

@app.delete("/documents/{filename}")
def remove_document(filename: str):

    # Prevent path traversal and invalid filenames.
    if (
        not filename
        or filename in {".", ".."}
        or Path(filename).name != filename
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid document filename.",
        )

    # Check that the document exists in the index.
    documents = list_documents()

    document_exists = any(
        document["filename"] == filename
        for document in documents
    )

    if not document_exists:
        raise HTTPException(
            status_code=404,
            detail="Document not found in the vector store.",
        )

    # Only delete files located inside the upload directory.
    upload_directory = UPLOAD_DIR.resolve()
    original_file = (UPLOAD_DIR / filename).resolve()

    if original_file.parent != upload_directory:
        raise HTTPException(
            status_code=400,
            detail="Invalid document path.",
        )

    # Remove indexed chunks.
    result = delete_document(filename)

    # Remove the original uploaded file if it exists.
    original_file_deleted = False

    if original_file.is_file():
        try:
            original_file.unlink()
            original_file_deleted = True

        except OSError as exc:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Indexed chunks were deleted, but the original "
                    f"file could not be removed: {exc}"
                ),
            ) from exc

    return {
        "message": "Document and indexed chunks deleted successfully.",
        "filename": filename,
        "deleted_chunks": result["deleted_chunks"],
        "original_file_deleted": original_file_deleted,
    }
