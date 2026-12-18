import logging

logger = logging.getLogger(__name__)


def create_chunks(pages, chunk_size, overlap, document_name):
    """Split page text into overlapping word-based chunks.

    Args:
        pages: List of dicts with 'page_number' and 'text' keys.
        chunk_size: Number of words per chunk.
        overlap: Number of overlapping words between chunks.
        document_name: Name of the source document.

    Returns:
        List of dicts with chunk metadata and text.
    """
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0")

    if overlap < 0:
        raise ValueError("Overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    chunks = []
    chunk_id = 1
    for page in pages:
        text = page["text"]
        words = text.split()
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_text = " ".join(words[start:end])
            chunks.append({
                "chunk_id": chunk_id,
                "document_name": document_name,
                "page_number": page["page_number"],
                "chunk_text": chunk_text
            })
            chunk_id += 1
            start += chunk_size - overlap

    logger.info("Created %d chunks from %s", len(chunks), document_name)
    return chunks
