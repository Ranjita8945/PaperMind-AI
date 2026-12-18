"""Document ingestion pipeline: upload, extract, chunk, embed, index."""

import os
import logging
import shutil
from typing import Dict, Any

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.pdf_extractor import extract_text_from_pdf
from src.text_chunker import create_chunks
from src.embedding_generator import EmbeddingGenerator
from src.vector_store import VectorStore
from .database import add_document, update_document_status, get_document_by_filename, add_document_chunk

logger = logging.getLogger(__name__)


def process_uploaded_pdf(
    file_path: str,
    original_filename: str,
    upload_dir: str,
    processed_dir: str,
    doc_id: int,
) -> Dict[str, Any]:
    """Process an uploaded PDF through the full RAG pipeline.

    Steps:
        1. Save the PDF to the upload directory
        2. Extract text page by page
        3. Create overlapping chunks
        4. Generate embeddings
        5. Build FAISS vector index
        6. Update document metadata in the database

    Returns:
        Dict with processing results.
    """
    try:
        # Ensure directories exist
        os.makedirs(upload_dir, exist_ok=True)
        os.makedirs(processed_dir, exist_ok=True)

        # Step 1: Save PDF to upload directory
        dest_path = os.path.join(upload_dir, original_filename)
        shutil.copy2(file_path, dest_path)
        file_size = os.path.getsize(dest_path)

        # Validate: reject empty files
        if file_size == 0:
            raise ValueError("Uploaded file is empty (0 bytes)")

        # Update document status
        update_document_status(
            doc_id,
            status="processing",
            file_size=file_size,
        )

        # Step 2: Extract text from PDF
        pages = extract_text_from_pdf(dest_path)
        if not pages:
            raise ValueError("PDF contains no pages")
        logger.info("Extracted %d pages from %s", len(pages), original_filename)

        # Validate: reject PDFs with no extractable text
        total_text_length = sum(len(p.get("text", "")) for p in pages)
        if total_text_length == 0:
            raise ValueError("PDF contains no extractable text")

        # Step 3: Create chunks
        chunks = create_chunks(
            pages,
            chunk_size=500,
            overlap=50,
            document_name=original_filename,
        )
        if not chunks:
            raise ValueError("No chunks created from PDF")
        logger.info("Created %d chunks", len(chunks))

        # Resolve document ID for chunk association
        doc_record = get_document_by_filename(original_filename)
        doc_db_id = doc_record["id"] if doc_record else doc_id

        # Store document-chunk associations in the database
        for chunk in chunks:
            add_document_chunk(
                doc_id=doc_db_id,
                chunk_id=chunk["chunk_id"],
                page_number=chunk["page_number"],
                chunk_text=chunk["chunk_text"],
            )

        # Step 4: Generate and save embeddings
        # Use a document-specific processed directory so that multiple
        # uploads do not overwrite each other's embeddings/chunks/index.
        doc_processed_dir = os.path.join(processed_dir, f"doc_{doc_id}")
        os.makedirs(doc_processed_dir, exist_ok=True)

        embed_gen = EmbeddingGenerator()
        result = embed_gen.generate_and_save(
            pdf_path=dest_path,
            output_dir=doc_processed_dir,
            chunk_size=500,
            overlap=50,
            document_name=original_filename,
        )

        # Step 5: Build and save FAISS index (document-specific path)
        index_path = os.path.join(doc_processed_dir, "research_paper.index")
        vs = VectorStore(index_path=index_path)
        vs_result = vs.build_and_save(result["embeddings_path"])
        logger.info(
            "Built FAISS index with %d vectors",
            vs_result["vector_count"],
        )

        # Step 6: Update document record
        update_document_status(
            doc_id,
            status="ready",
            chunk_count=len(chunks),
            vector_count=vs_result["vector_count"],
        )

        return {
            "status": "success",
            "chunk_count": len(chunks),
            "total_chunks": len(chunks),
            "vector_count": vs_result["vector_count"],
            "pages": len(pages),
            "total_pages": len(pages),
        }

    except Exception as exc:
        logger.error("Error processing PDF %s: %s", original_filename, exc)
        update_document_status(doc_id, status="error")
        return {
            "status": "error",
            "error": str(exc),
        }