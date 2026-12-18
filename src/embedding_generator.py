import logging
import os
import json

import numpy as np
from sentence_transformers import SentenceTransformer

from src.pdf_extractor import extract_text_from_pdf
from src.text_chunker import create_chunks

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None

    def _load_model(self):
        if self.model is None:
            logger.info("Loading embedding model: %s", self.model_name)
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def generate_and_save(self, pdf_path, output_dir="data/processed",
                          chunk_size=500, overlap=50, document_name=None):
        if document_name is None:
            document_name = os.path.basename(pdf_path)

        pages = extract_text_from_pdf(pdf_path)
        chunks = create_chunks(
            pages,
            chunk_size=chunk_size,
            overlap=overlap,
            document_name=document_name,
        )

        model = self._load_model()
        chunk_texts = [chunk["chunk_text"] for chunk in chunks]
        embeddings = model.encode(chunk_texts)

        os.makedirs(output_dir, exist_ok=True)
        embeddings_path = os.path.join(output_dir, "embeddings.npy")
        chunks_path = os.path.join(output_dir, "chunks.json")

        np.save(embeddings_path, embeddings)
        with open(chunks_path, "w", encoding="utf-8") as file:
            json.dump(chunks, file, ensure_ascii=False, indent=4)

        logger.info("Generated %d embeddings", len(chunks))

        return {
            "chunk_count": len(chunks),
            "embeddings_path": embeddings_path,
            "chunks_path": chunks_path,
        }
