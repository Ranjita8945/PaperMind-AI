"""FastAPI backend for Research Paper Assistant."""

import os
import sys
import logging
import shutil
from typing import List

# Ensure the project root is on sys.path so the app can be launched
# both as `uvicorn app.backend.main:app` (from project root) and
# as `uvicorn main:app` (from the app/backend/ directory).
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.backend.config import settings
from app.backend.database import (
    init_db,
    add_document,
    update_document_status,
    get_documents,
    get_document,
    delete_document,
    get_history,
    get_connection,
)
from app.backend.schemas import (
    UploadResponse,
    AskRequest,
    AskResponse,
    QueryRequest,
    QueryResponse,
    QueryChunk,
    EvaluateRequest,
    EvaluateResponse,
    EvaluateChunkResult,
    AnswerRequest,
    AnswerResponse,
    AnswerSource,
    DocumentInfo,
    ConversationEntry,
    HealthResponse,
    SourceReference,
)
from app.backend.ingest import process_uploaded_pdf
from app.backend.query import process_question, retrieve_chunks_only, evaluate_retrieval

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Research Paper Assistant",
    description="RAG-based research paper Q&A API",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    """Initialize database on startup."""
    os.makedirs(settings.upload_dir, exist_ok=True)
    os.makedirs(settings.processed_dir, exist_ok=True)
    init_db()


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM documents")
        doc_count = cursor.fetchone()[0]
    finally:
        conn.close()

    return HealthResponse(
        status="healthy",
        database="sqlite",
        documents=doc_count,
    )


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(
    file: UploadFile = File(...),
):
    """Upload and process a PDF research paper."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    # Create document record
    doc_id = add_document(
        filename=file.filename,
        original_name=file.filename,
        status="processing",
    )

    # Save uploaded file temporarily
    temp_path = os.path.join(settings.upload_dir, f"temp_{file.filename}")
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Validate: reject empty files before processing
        temp_size = os.path.getsize(temp_path)
        if temp_size == 0:
            os.remove(temp_path)
            update_document_status(doc_id, status="error")
            raise HTTPException(status_code=400, detail="Uploaded file is empty (0 bytes)")

        # Process through RAG pipeline
        result = process_uploaded_pdf(
            file_path=temp_path,
            original_filename=file.filename,
            upload_dir=settings.upload_dir,
            processed_dir=settings.processed_dir,
            doc_id=doc_id,
        )

        # Clean up temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)

        if result["status"] == "error":
            raise HTTPException(status_code=500, detail=result["error"])

        return UploadResponse(
            document_id=doc_id,
            filename=file.filename,
            status="success",
            chunk_count=result["chunk_count"],
            total_chunks=result["total_chunks"],
            total_pages=result["total_pages"],
            message="Document uploaded successfully",
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Upload error: %s", exc)
        update_document_status(doc_id, status="error")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """Ask a question about uploaded documents."""
    result = process_question(
        question=request.question,
        top_k=request.top_k,
    )

    sources = [
        SourceReference(
            document_name=s["document_name"],
            page_number=s["page_number"],
            chunk_text=s["chunk_text"],
            similarity=s.get("similarity"),
        )
        for s in result["sources"]
    ]

    return AskResponse(
        answer=result["answer"],
        sources=sources,
        conversation_id=result["conversation_id"] or 0,
    )


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Retrieve relevant chunks for a question (no answer generation).

    Executes the hybrid retrieval pipeline (FAISS + BM25 + RRF +
    Cross-Encoder reranking) and returns the top matching chunks
    with their source document and page metadata.
    """
    question = request.question.strip()

    # Validate: reject empty or whitespace-only questions
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        chunks = retrieve_chunks_only(question, top_k=5)

        return QueryResponse(
            question=question,
            total_results=len(chunks),
            retrieved_chunks=[
                QueryChunk(
                    chunk_id=c["chunk_id"],
                    document_name=c["document_name"],
                    page_number=c["page_number"],
                    chunk_text=c["chunk_text"],
                    similarity=c.get("similarity"),
                )
                for c in chunks
            ],
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Query error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/answer", response_model=AnswerResponse)
async def answer_question(request: AnswerRequest):
    """Answer a question using retrieved context and the configured LLM.

    Executes the hybrid retrieval pipeline (FAISS + BM25 + RRF +
    Cross-Encoder reranking), builds context from retrieved chunks,
    and generates an answer using Groq (or the configured provider).

    No LLM call is made if no relevant chunks are retrieved.
    """
    question = request.question.strip()

    # Validate: reject empty or whitespace-only questions
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        # Step 1: Hybrid retrieval using existing pipeline
        chunks = retrieve_chunks_only(question, top_k=request.top_k)

        # Hallucination prevention: if no chunks retrieved, do not call LLM
        if not chunks:
            return AnswerResponse(
                question=question,
                answer=(
                    "I couldn't find any relevant information in the uploaded "
                    "documents to answer your question. Please try uploading "
                    "a document or rephrasing your question."
                ),
                sources=[],
                status="no_context",
            )

        # Step 2: Generate answer using answer_generator (Groq/OpenAI/mock)
        from app.backend.answer_generator import generate_answer

        answer = generate_answer(question, chunks)

        # Step 3: Build source references from retrieved chunks
        sources = [
            AnswerSource(
                document_name=c.get("document_name", "unknown"),
                page_number=c.get("page_number", 0),
                chunk_id=c.get("chunk_id", "unknown"),
            )
            for c in chunks
        ]

        logger.info("Answered question: %s (sources=%d)", question, len(sources))

        return AnswerResponse(
            question=question,
            answer=answer,
            sources=sources,
            status="success",
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Answer error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/evaluate", response_model=EvaluateResponse)
async def run_evaluation(request: EvaluateRequest):
    """Run retrieval evaluation against the evaluation question set.

    Computes Hit@5, Precision@5, and MRR metrics using the hybrid
    retrieval pipeline (FAISS + BM25 + RRF + Cross-Encoder reranking).
    """
    try:
        result = evaluate_retrieval(
            eval_path="data/evaluation_questions.json",
            top_k=request.top_k,
        )

        return EvaluateResponse(
            total_questions=result["total_questions"],
            successful_hits=result["successful_hits"],
            hit_at_5=result["hit_at_5"],
            precision_at_5=result["precision_at_5"],
            mrr=result["mrr"],
            results=[
                EvaluateChunkResult(
                    question=r["question"],
                    retrieved_chunk_ids=r["retrieved_chunk_ids"],
                    retrieved_pages=r["retrieved_pages"],
                    relevant_chunk_ids=r["relevant_chunk_ids"],
                    relevant_pages=r["relevant_pages"],
                    hit=r["hit"],
                    precision=r["precision"],
                    reciprocal_rank=r["reciprocal_rank"],
                )
                for r in result["results"]
            ],
        )

    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("Evaluation error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/documents", response_model=List[DocumentInfo])
async def list_documents():
    """List all uploaded documents."""
    docs = get_documents()
    return [DocumentInfo(**doc) for doc in docs]


@app.get("/history", response_model=List[ConversationEntry])
async def get_conversation_history(limit: int = 50):
    """Get conversation history."""
    history = get_history(limit=limit)
    # Parse string fields back to lists
    entries = []
    for entry in history:
        import ast
        try:
            doc_ids = ast.literal_eval(entry["document_ids"]) if entry["document_ids"] else []
        except (ValueError, SyntaxError):
            doc_ids = []
        try:
            sources = ast.literal_eval(entry["sources"]) if entry["sources"] else []
        except (ValueError, SyntaxError):
            sources = []
        entries.append(ConversationEntry(
            id=entry["id"],
            question=entry["question"],
            answer=entry["answer"],
            timestamp=entry["timestamp"],
            document_ids=doc_ids,
            sources=sources,
        ))
    return entries


@app.delete("/documents/{doc_id}")
async def remove_document(doc_id: int):
    """Delete a document by ID."""
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    # Delete the file from disk
    file_path = os.path.join(settings.upload_dir, doc["filename"])
    if os.path.exists(file_path):
        os.remove(file_path)

    # Delete document-specific vector index and chunks
    doc_processed_dir = os.path.join(settings.processed_dir, f"doc_{doc_id}")
    if os.path.exists(doc_processed_dir):
        shutil.rmtree(doc_processed_dir)

    success = delete_document(doc_id)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to delete document")

    return {"message": f"Document {doc_id} deleted successfully"}