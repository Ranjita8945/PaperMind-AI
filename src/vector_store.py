import logging
import os

import numpy as np
import faiss

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, index_path="data/processed/research_paper.index"):
        self.index_path = index_path
        self.index = None
        self.dimension = None

    def build_and_save(self, embeddings_path):
        embeddings = np.load(embeddings_path)
        embeddings = embeddings.astype("float32")
        faiss.normalize_L2(embeddings)

        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)

        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)

        logger.info(
            "FAISS index built with %d vectors",
            self.index.ntotal,
        )

        return {
            "vector_count": self.index.ntotal,
            "dimension": self.dimension,
            "index_path": self.index_path,
        }

    def load(self):
        if self.index is None:
            self.index = faiss.read_index(self.index_path)
            self.dimension = self.index.d
        return self.index

    def search(self, query_embedding, top_k=10):
        if self.index is None:
            self.load()
        scores, indices = self.index.search(query_embedding, top_k)
        return scores, indices