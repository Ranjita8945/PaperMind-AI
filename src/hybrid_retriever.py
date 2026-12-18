import glob
import json
import logging
import os
import tempfile
from typing import Dict, List, Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.bm25_retriever import BM25Retriever
from src.reranker import Reranker
from src.vector_store import VectorStore

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _make_chunk_key(chunk: Dict[str, Any]) -> str:
    """Create a unique composite key for a chunk across documents.

    chunk_id resets to 1 for each document (see text_chunker.py), so
    we combine document_name + chunk_id to avoid RRF key collisions.
    """
    return f"{chunk.get('document_name', 'unknown')}_{chunk.get('chunk_id', 0)}"


def reciprocal_rank_fusion(faiss_results, bm25_results, k=60):

    scores = {}

    for rank, chunk in enumerate(faiss_results, start=1):
        chunk_key = _make_chunk_key(chunk)

        if chunk_key not in scores:
            scores[chunk_key] = 0

        scores[chunk_key] += 1 / (k + rank)

    for rank, result in enumerate(bm25_results, start=1):
        chunk = result["chunk"]
        chunk_key = _make_chunk_key(chunk)

        if chunk_key not in scores:
            scores[chunk_key] = 0

        scores[chunk_key] += 1 / (k + rank)

    return scores


class HybridRetriever:
    def __init__(self, processed_dir: str = "data/processed"):
        self.processed_dir = processed_dir
        self.reranker = Reranker()
        self._embedding_model = None

    def _discover_document_dirs(self) -> List[str]:
        if not os.path.exists(self.processed_dir):
            return []
        dirs = []
        for entry in os.listdir(self.processed_dir):
            full_path = os.path.join(self.processed_dir, entry)
            if os.path.isdir(full_path) and entry.startswith("doc_"):
                dirs.append(full_path)
        return sorted(dirs)

    def _get_embedding_model(self):
        if self._embedding_model is None:
            logger.info("Loading embedding model: %s", EMBEDDING_MODEL_NAME)
            self._embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return self._embedding_model

    def _search_all_faiss(self, question: str, top_k_per_doc: int = 10) -> List[Dict[str, Any]]:
        all_results: List[Dict[str, Any]] = []
        model = self._get_embedding_model()
        for doc_dir in self._discover_document_dirs():
            index_path = os.path.join(doc_dir, "research_paper.index")
            chunks_path = os.path.join(doc_dir, "chunks.json")
            if not os.path.exists(index_path) or not os.path.exists(chunks_path):
                continue
            try:
                vs = VectorStore(index_path=index_path)
                index = vs.load()
                with open(chunks_path, "r", encoding="utf-8") as f:
                    chunks = json.load(f)
                if not chunks:
                    continue
                question_embedding = model.encode([question]).astype("float32")
                faiss.normalize_L2(question_embedding)
                k = min(top_k_per_doc, len(chunks))
                scores, indices = index.search(question_embedding, k)
                for idx, score in zip(indices[0], scores[0]):
                    if 0 <= idx < len(chunks):
                        chunk = dict(chunks[idx])
                        chunk["similarity"] = float(score)
                        all_results.append(chunk)
            except Exception as exc:
                logger.warning("Failed to search doc dir %s: %s", doc_dir, exc)
        return all_results

    def _search_all_bm25(self, question: str, top_k: int = 10) -> List[Dict[str, Any]]:
        all_chunks: List[Dict[str, Any]] = []
        for doc_dir in self._discover_document_dirs():
            chunks_path = os.path.join(doc_dir, "chunks.json")
            if os.path.exists(chunks_path):
                try:
                    with open(chunks_path, "r", encoding="utf-8") as f:
                        chunks = json.load(f)
                    all_chunks.extend(chunks)
                except Exception as exc:
                    logger.warning("Failed to load chunks from %s: %s", chunks_path, exc)
        if not all_chunks:
            return []
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False, encoding="utf-8"
            ) as tmp:
                json.dump(all_chunks, tmp, ensure_ascii=False)
                tmp_path = tmp.name
            bm25 = BM25Retriever(chunks_path=tmp_path)
            results = bm25.retrieve_bm25(question, top_k=top_k)
            return results
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def hybrid_retrieve(self, question: str, top_k: int = 5) -> List[Dict[str, Any]]:
        faiss_results = self._search_all_faiss(question, top_k_per_doc=10)
        bm25_results = self._search_all_bm25(question, top_k=10)
        scores = reciprocal_rank_fusion(faiss_results, bm25_results)
        chunk_lookup: Dict[str, Dict[str, Any]] = {}
        for chunk in faiss_results:
            chunk_lookup[_make_chunk_key(chunk)] = chunk
        for result in bm25_results:
            chunk = result["chunk"]
            chunk_lookup[_make_chunk_key(chunk)] = chunk
        ranked_chunks = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )
        candidate_chunks = [
            chunk_lookup[chunk_key]
            for chunk_key, _score in ranked_chunks
        ]
        final_results = self.reranker.rerank_chunks(
            question,
            candidate_chunks,
            top_k=top_k
        )
        logger.info("Hybrid retrieval returned %d chunks", len(final_results))
        return final_results
