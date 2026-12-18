import pymupdf
import os
import logging

logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file page by page.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        List of dicts with 'page_number' and 'text' keys.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    doc = pymupdf.open(pdf_path)
    pages = []

    try:
        for page in doc:
            page_text = page.get_text()
            page_data = {
                "page_number": page.number + 1,
                "text": page_text
            }
            pages.append(page_data)
    finally:
        doc.close()

    logger.info("Extracted %d pages from %s", len(pages), pdf_path)
    return pages