import logging

from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class Reranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self.model = None

    def _load_model(self):
        if self.model is None:
            logger.info("Loading reranker model: %s", self.model_name)
            self.model = CrossEncoder(self.model_name)
        return self.model

    def rerank_chunks(self, question, candidate_chunks, top_k=5):
        if not candidate_chunks:
            return []

        model = self._load_model()
        candidate_pairs = [(question, chunk["chunk_text"]) for chunk in candidate_chunks]
        scores = model.predict(candidate_pairs)

        ranked_results = sorted(
            zip(scores, candidate_chunks),
            key=lambda item: item[0],
            reverse=True,
        )

        final_results = []
        for score, chunk in ranked_results[:top_k]:
            final_results.append(chunk)

        logger.info("Reranked to %d results", len(final_results))
        return final_results