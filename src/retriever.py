import logging
import json

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from src.vector_store import VectorStore

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        index_path="data/processed/research_paper.index",
        chunks_path="data/processed/chunks.json",
    ):
        self.model_name = model_name
        self.index_path = index_path
        self.chunks_path = chunks_path
        self.model = None
        self.index = None
        self.chunks = None

    def _load_model(self):
        if self.model is None:
            logger.info("Loading embedding model: %s", self.model_name)
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def _load_index_and_chunks(self):
        if self.index is None or self.chunks is None:
            vs = VectorStore(index_path=self.index_path)
            self.index = vs.load()
            with open(self.chunks_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
        return self.index, self.chunks

    def retrieve_chunks(self, question, top_k=10):
        model = self._load_model()
        _, chunks = self._load_index_and_chunks()

        question_embedding = model.encode([question]).astype("float32")
        faiss.normalize_L2(question_embedding)

        scores, indices = self.index.search(question_embedding, top_k)

        retrieved_chunks = []
        for idx, score in zip(indices[0], scores[0]):
            if 0 <= idx < len(chunks):
                chunk = chunks[idx]
                chunk_with_score = dict(chunk)
                chunk_with_score["similarity"] = float(score)
                retrieved_chunks.append(chunk_with_score)

        logger.info("Retrieved %d chunks", len(retrieved_chunks))
        return retrieved_chunks