"""Question answering pipeline: retrieve, rerank, generate answer."""

import json
import logging
import os
import sys
from typing import List, Dict, Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.hybrid_retriever import HybridRetriever
from .answer_generator import generate_answer, build_context
from .database import add_conversation, get_document_by_filename

logger = logging.getLogger(__name__)


def _load_evaluation_data(eval_path: str) -> List[Dict[str, Any]]:
    """Load evaluation questions from a JSON file."""
    with open(eval_path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_retrieval(
    eval_path: str = "data/evaluation_questions.json",
    top_k: int = 5,
) -> Dict[str, Any]:
    """Run retrieval evaluation against a set of questions.

    Computes Hit@5, Precision@5, and MRR metrics.

    Args:
        eval_path: Path to the evaluation questions JSON file.
        top_k: Number of chunks to retrieve per question.

    Returns:
        Dict with aggregate metrics and per-question results.
    """
    if not os.path.exists(eval_path):
        raise FileNotFoundError(f"Evaluation file not found: {eval_path}")

    eval_data = _load_evaluation_data(eval_path)
    retriever = HybridRetriever()

    total_hits = 0
    total_precision = 0.0
    total_reciprocal_rank = 0.0
    results = []

    for item in eval_data:
        question = item["question"]
        relevant_pages = item.get("relevant_pages", [])
        relevant_chunk_ids = item.get("relevant_chunk_ids", [])

        # Retrieve top chunks
        chunks = retrieve_chunks_only(question, top_k=top_k)

        retrieved_chunk_ids = [c["chunk_id"] for c in chunks]
        retrieved_pages = [c["page_number"] for c in chunks]

        # Determine relevance
        if relevant_chunk_ids:
            relevance = [cid in relevant_chunk_ids for cid in retrieved_chunk_ids]
        else:
            relevance = [page in relevant_pages for page in retrieved_pages]

        relevant_retrieved = sum(relevance)
        precision = relevant_retrieved / top_k if top_k > 0 else 0.0
        hit = any(relevance)

        if hit:
            total_hits += 1

        reciprocal_rank = 0.0
        for rank, is_relevant in enumerate(relevance, start=1):
            if is_relevant:
                reciprocal_rank = 1.0 / rank
                break

        total_precision += precision
        total_reciprocal_rank += reciprocal_rank

        results.append({
            "question": question,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "retrieved_pages": retrieved_pages,
            "relevant_chunk_ids": relevant_chunk_ids,
            "relevant_pages": relevant_pages,
            "hit": hit,
            "precision": round(precision, 4),
            "reciprocal_rank": round(reciprocal_rank, 4),
        })

    total_questions = len(eval_data)
    hit_at_5 = total_hits / total_questions if total_questions > 0 else 0.0
    precision_at_5 = total_precision / total_questions if total_questions > 0 else 0.0
    mrr = total_reciprocal_rank / total_questions if total_questions > 0 else 0.0

    logger.info(
        "Evaluation complete: Hit@5=%.3f, Precision@5=%.3f, MRR=%.3f",
        hit_at_5, precision_at_5, mrr,
    )

    return {
        "total_questions": total_questions,
        "successful_hits": total_hits,
        "hit_at_5": round(hit_at_5, 4),
        "precision_at_5": round(precision_at_5, 4),
        "mrr": round(mrr, 4),
        "results": results,
    }


def retrieve_chunks_only(
    question: str,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Retrieve relevant chunks without generating an answer.

    Executes the full hybrid retrieval pipeline (FAISS + BM25 + RRF +
    Cross-Encoder reranking) and returns the top chunks with metadata.

    Args:
        question: User's question.
        top_k: Number of chunks to return.

    Returns:
        List of chunk dicts with document_name, page_number, chunk_text,
        similarity, and chunk_id.
    """
    try:
        retriever = HybridRetriever()
        results = retriever.hybrid_retrieve(question, top_k=top_k)

        chunks = []
        for chunk in results:
            chunks.append({
                "chunk_id": f"{chunk.get('document_name', 'unknown')}_{chunk.get('chunk_id', 0)}",
                "document_name": chunk.get("document_name", "unknown"),
                "page_number": chunk.get("page_number", 0),
                "chunk_text": chunk.get("chunk_text", ""),
                "similarity": chunk.get("similarity"),
            })

        logger.info("Retrieved %d chunks for question: %s", len(chunks), question)
        return chunks

    except Exception as exc:
        logger.error("Error retrieving chunks: %s", exc)
        return []


def process_question(
    question: str,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Process a user question through the RAG pipeline.

    Steps:
        1. Hybrid retrieval (FAISS + BM25 + RRF + Cross-Encoder rerank)
        2. Answer generation using LLM
        3. Save conversation to database

    Returns:
        Dict with answer, sources, and conversation ID.
    """
    try:
        # Step 1: Hybrid retrieval
        retriever = HybridRetriever()
        results = retriever.hybrid_retrieve(question, top_k=top_k)

        # Step 2: Generate answer
        answer = generate_answer(question, results)

        # Step 3: Build source references
        sources = []
        for chunk in results:
            sources.append({
                "document_name": chunk.get("document_name", "unknown"),
                "page_number": chunk.get("page_number", 0),
                "chunk_text": chunk.get("chunk_text", "")[:500],
                "similarity": chunk.get("similarity"),
            })

        # Step 4: Save to conversation history
        # Resolve document names to actual document IDs for proper tracking
        doc_names = list(set(s["document_name"] for s in sources))
        doc_ids = []
        for name in doc_names:
            doc = get_document_by_filename(name)
            if doc:
                doc_ids.append(doc["id"])
        conv_id = add_conversation(
            question=question,
            answer=answer,
            document_ids=doc_ids,
            sources=sources,
        )

        logger.info("Processed question: %s (conv_id=%d)", question, conv_id)

        return {
            "answer": answer,
            "sources": sources,
            "conversation_id": conv_id,
        }

    except Exception as exc:
        logger.error("Error processing question: %s", exc)
        return {
            "answer": f"Error processing your question: {str(exc)}",
            "sources": [],
            "conversation_id": None,
        }