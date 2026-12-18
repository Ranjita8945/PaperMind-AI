import logging
import json
import re

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


class BM25Retriever:
    def __init__(self, chunks_path="data/processed/chunks.json"):
        self.chunks_path = chunks_path
        self.chunks = None
        self.bm25 = None

    def _load(self):
        if self.chunks is None or self.bm25 is None:
            with open(self.chunks_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            tokenized_chunks = [self._tokenize(c["chunk_text"]) for c in self.chunks]
            self.bm25 = BM25Okapi(tokenized_chunks)
        return self.chunks, self.bm25

    @staticmethod
    def _tokenize(text):
        stopwords = {
            "what", "is", "the", "a", "an",
            "of", "and", "in", "to", "for",
            "how", "does", "do",
        }
        words = re.findall(r"\w+", text.lower())
        return [word for word in words if word not in stopwords]

    def retrieve_bm25(self, question, top_k=5):
        chunks, bm25 = self._load()
        tokenized_query = self._tokenize(question)

        scores = bm25.get_scores(tokenized_query)
        top_indices = scores.argsort()[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "score": float(scores[idx]),
                "chunk": chunks[idx],
            })

        logger.info("Retrieved %d BM25 results", len(results))
        return results
