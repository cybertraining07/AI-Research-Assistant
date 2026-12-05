
from datetime import date
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException, UploadFile, File, Query

from app.llm.ollama_client import generate_response
from app.llm.rag import answer_question
from app.ingestion.document_loader import extract_text
from app.ingestion.pipeline import ingest_document
from app.retrieval.vector_store import (
    list_documents,
    list_documents_with_metadata,
    search_documents,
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
    version="0.6.0",
)


def validate_filename(filename: str):
    """Reject empty filenames and paths outside the upload directory."""
    if (
        not filename
        or filename in {".", ".."}
        or Path(filename).name != filename
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid document filename.",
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
        result = answer_question(
            question=request.question,
            top_k=request.top_k,
            mode=request.mode,
            rerank=request.rerank,
        )

        return AskResponse(
            answer=result["answer"],
            sources=result["sources"],
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


# =====================================================
# DOCUMENT UPLOAD AND INGESTION
# =====================================================

@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Invalid document filename.",
        )

    validate_filename(file.filename)

    file_extension = Path(file.filename).suffix.lower()

    if file_extension not in {".pdf", ".txt"}:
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
            detail="The uploaded file exceeds the 10 MB limit.",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Generate a unique filename to avoid overwriting uploads.
    filename = f"{uuid4().hex}{file_extension}"
    file_path = UPLOAD_DIR / filename

    try:
        file_path.write_bytes(content)

        extracted_text = extract_text(str(file_path))

        if not extracted_text or not extracted_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No readable text was extracted from the uploaded file.",
            )

        ingestion_result = ingest_document(str(file_path))

        return {
            "message": "Document uploaded and indexed successfully.",
            "filename": filename,
            "characters_extracted": len(extracted_text),
            "chunks_created": ingestion_result["chunks_created"],
            "embeddings_generated": ingestion_result[
                "embeddings_generated"
            ],
            "skipped": ingestion_result["skipped"],
            "version": ingestion_result["version"],
            "preview": extracted_text[:500],
        }

    except HTTPException:
        file_path.unlink(missing_ok=True)
        raise

    except ValueError as exc:
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except RuntimeError as exc:
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    except OSError as exc:
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Could not save or process the uploaded document.",
        ) from exc


# =====================================================
# LIST DOCUMENTS WITH FULL METADATA
# =====================================================

@app.get("/documents")
def get_documents():
    documents = list_documents_with_metadata()

    return {
        "total_documents": len(documents),
        "documents": documents,
    }


# =====================================================
# SEARCH, FILTER, SORT AND PAGINATE DOCUMENTS
# =====================================================

@app.get("/documents/search")
def search_document_library(
    q: str = Query(default="", max_length=255),
    version: int | None = Query(default=None, ge=1),
    ingested_after: date | None = None,
    ingested_before: date | None = None,
    sort_by: str = Query(
        default="filename",
        pattern="^(filename|file_size|modified_at|ingested_at|chunks|version)$",
    ),
    sort_order: str = Query(
        default="asc",
        pattern="^(asc|desc)$",
    ),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
):
    if (
        ingested_after is not None
        and ingested_before is not None
        and ingested_after > ingested_before
    ):
        raise HTTPException(
            status_code=400,
            detail="ingested_after cannot be later than ingested_before.",
        )

    try:
        result = search_documents(
            search=q,
            version=version,
            ingested_after=(
                ingested_after.isoformat()
                if ingested_after else None
            ),
            ingested_before=(
                ingested_before.isoformat() + "T23:59:59.999999"
                if ingested_before else None
            ),
            sort_by=sort_by,
            sort_order=sort_order,
            page=page,
            page_size=page_size,
        )

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


# =====================================================
# GET INDIVIDUAL DOCUMENT DETAILS
# =====================================================

@app.get("/documents/{filename}")
def get_document_details(filename: str):
    validate_filename(filename)

    documents = list_documents_with_metadata()

    document = next(
        (
            item
            for item in documents
            if item["filename"] == filename
        ),
        None,
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found in the vector store.",
        )

    return {
        "document": document,
    }


# =====================================================
# MANUAL DOCUMENT RE-INGESTION
# =====================================================

@app.post("/documents/{filename}/reingest")
def reingest_existing_document(filename: str):
    validate_filename(filename)

    file_path = UPLOAD_DIR / filename

    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Original uploaded document not found.",
        )

    try:
        result = ingest_document(str(file_path))

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Document re-ingestion failed: {exc}",
        ) from exc

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Document processing service unavailable: {exc}",
        ) from exc

    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Document file operation failed: {exc}",
        ) from exc

    return {
        "message": "Document re-ingestion check completed.",
        "filename": filename,
        "chunks_created": result["chunks_created"],
        "embeddings_generated": result["embeddings_generated"],
        "skipped": result["skipped"],
        "reason": result.get("reason"),
        "version": result["version"],
    }


# =====================================================
# DELETE DOCUMENT AND ORIGINAL UPLOAD
# =====================================================

@app.delete("/documents/{filename}")
def remove_document(filename: str):
    validate_filename(filename)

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

    upload_directory = UPLOAD_DIR.resolve()
    original_file = (UPLOAD_DIR / filename).resolve()

    if original_file.parent != upload_directory:
        raise HTTPException(
            status_code=400,
            detail="Invalid document path.",
        )

    result = delete_document(filename)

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
