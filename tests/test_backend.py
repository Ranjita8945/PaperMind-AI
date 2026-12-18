"""Integration tests for the Research Paper Assistant backend.

Uses mock LLM responses for automated testing.
"""

import os
import sys
import json
import tempfile
import shutil
from fastapi.testclient import TestClient

# Add project root to path so the backend package can be imported
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

# Set test environment before importing app
os.environ["DATABASE_PATH"] = "data/test_research_paper.db"
os.environ["UPLOAD_DIR"] = "data/test_papers"
os.environ["PROCESSED_DIR"] = "data/test_processed"
os.environ["LLM_PROVIDER"] = "mock"
os.environ["CORS_ORIGINS"] = "http://localhost:8501"

from app.backend.main import app
from app.backend.database import init_db, get_connection

client = TestClient(app)


def setup_function():
    """Initialize test database before each test."""
    os.makedirs("data/test_papers", exist_ok=True)
    os.makedirs("data/test_processed", exist_ok=True)
    init_db()


def teardown_function():
    """Clean up test database after each test."""
    if os.path.exists("data/test_research_paper.db"):
        os.remove("data/test_research_paper.db")


def test_health_endpoint():
    """Test the /health endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["database"] == "sqlite"


def test_upload_endpoint():
    """Test the /upload endpoint with a minimal PDF."""
    # Create a minimal test PDF
    import pymupdf

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = tmp.name

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), "This is a test research paper about machine learning.")
    doc.save(tmp_path)
    doc.close()

    with open(tmp_path, "rb") as f:
        response = client.post(
            "/upload",
            files={"file": ("test.pdf", f, "application/pdf")},
        )

    os.remove(tmp_path)

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["chunk_count"] > 0
    assert "document_id" in data
    assert "total_pages" in data
    assert "total_chunks" in data


def test_upload_invalid_file():
    """Test that non-PDF files are rejected."""
    response = client.post(
        "/upload",
        files={"file": ("test.txt", b"not a pdf", "text/plain")},
    )
    assert response.status_code == 400


def test_ask_endpoint():
    """Test the /ask endpoint."""
    # First upload a document
    import pymupdf

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = tmp.name

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Self-attention is a mechanism that allows models to weigh different parts of input differently.")
    doc.save(tmp_path)
    doc.close()

    with open(tmp_path, "rb") as f:
        upload_resp = client.post(
            "/upload",
            files={"file": ("attention.pdf", f, "application/pdf")},
        )
    os.remove(tmp_path)

    assert upload_resp.status_code == 200

    # Now ask a question
    response = client.post(
        "/ask",
        json={"question": "What is self-attention?", "top_k": 5},
    )
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "sources" in data
    assert "conversation_id" in data


def test_documents_endpoint():
    """Test the /documents endpoint."""
    response = client.get("/documents")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)


def test_history_endpoint():
    """Test the /history endpoint."""
    response = client.get("/history")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)


if __name__ == "__main__":
    test_health_endpoint()
    print("test_health_endpoint PASSED")
    test_upload_endpoint()
    print("test_upload_endpoint PASSED")
    test_upload_invalid_file()
    print("test_upload_invalid_file PASSED")
    test_ask_endpoint()
    print("test_ask_endpoint PASSED")
    test_documents_endpoint()
    print("test_documents_endpoint PASSED")
    test_history_endpoint()
    print("test_history_endpoint PASSED")
    print("\nAll tests passed!")