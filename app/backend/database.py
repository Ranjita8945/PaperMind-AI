"""SQLite database for document metadata and conversation history."""

import sqlite3
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any

from .config import settings

logger = logging.getLogger(__name__)


def get_connection() -> sqlite3.Connection:
    """Get a SQLite connection with row factory."""
    conn = sqlite3.connect(settings.database_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize the database with required tables."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                original_name TEXT NOT NULL,
                upload_timestamp TEXT NOT NULL,
                chunk_count INTEGER DEFAULT 0,
                vector_count INTEGER DEFAULT 0,
                status TEXT DEFAULT 'processing',
                file_size INTEGER DEFAULT 0
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                document_ids TEXT DEFAULT '[]',
                sources TEXT DEFAULT '[]'
            )
        """)
        conn.commit()
        logger.info("Database initialized successfully")
    finally:
        conn.close()


def add_document(
    filename: str,
    original_name: str,
    chunk_count: int = 0,
    vector_count: int = 0,
    status: str = "processing",
    file_size: int = 0,
) -> int:
    """Add a document record and return its ID."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO documents
            (filename, original_name, upload_timestamp, chunk_count,
             vector_count, status, file_size)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                original_name,
                datetime.utcnow().isoformat(),
                chunk_count,
                vector_count,
                status,
                file_size,
            ),
        )
        conn.commit()
        doc_id = cursor.lastrowid
        logger.info("Added document: %s (id=%d)", original_name, doc_id)
        return doc_id
    finally:
        conn.close()


def update_document_status(doc_id: int, status: str, **kwargs):
    """Update a document's status and optional fields."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        fields = ["status = ?"]
        values = [status]
        for key, val in kwargs.items():
            fields.append(f"{key} = ?")
            values.append(val)
        values.append(doc_id)
        cursor.execute(
            f"UPDATE documents SET {', '.join(fields)} WHERE id = ?",
            values,
        )
        conn.commit()
    finally:
        conn.close()


def get_documents() -> List[Dict[str, Any]]:
    """Return all documents ordered by upload timestamp descending."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, filename, original_name, upload_timestamp,
                   chunk_count, vector_count, status, file_size
            FROM documents
            ORDER BY upload_timestamp DESC
            """
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_document(doc_id: int) -> Optional[Dict[str, Any]]:
    """Return a single document by ID."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, filename, original_name, upload_timestamp,
                   chunk_count, vector_count, status, file_size
            FROM documents WHERE id = ?
            """,
            (doc_id,),
        )
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_document_by_filename(filename: str) -> Optional[Dict[str, Any]]:
    """Return a document record by its filename."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, filename, original_name, upload_timestamp,
                   chunk_count, vector_count, status, file_size
            FROM documents WHERE filename = ?
            ORDER BY upload_timestamp DESC
            LIMIT 1
            """,
            (filename,),
        )
        row = cursor.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def add_document_chunk(
    doc_id: int,
    chunk_id: int,
    page_number: int,
    chunk_text: str,
) -> None:
    """Associate a chunk with a document in the database."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL,
                chunk_id INTEGER NOT NULL,
                page_number INTEGER NOT NULL,
                chunk_text TEXT NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(id)
            )
            """
        )
        cursor.execute(
            """
            INSERT INTO document_chunks (doc_id, chunk_id, page_number, chunk_text)
            VALUES (?, ?, ?, ?)
            """,
            (doc_id, chunk_id, page_number, chunk_text),
        )
        conn.commit()
    finally:
        conn.close()


def get_chunks_for_document(doc_id: int) -> List[Dict[str, Any]]:
    """Return all chunks associated with a document."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT chunk_id, page_number, chunk_text
            FROM document_chunks
            WHERE doc_id = ?
            ORDER BY chunk_id
            """,
            (doc_id,),
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def delete_document(doc_id: int) -> bool:
    """Delete a document record and its associated chunks."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM document_chunks WHERE doc_id = ?", (doc_id,))
        cursor.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def add_conversation(
    question: str,
    answer: str,
    document_ids: List[int] = None,
    sources: List[Dict[str, Any]] = None,
) -> int:
    """Add a conversation entry and return its ID."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO conversations
            (question, answer, timestamp, document_ids, sources)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                question,
                answer,
                datetime.utcnow().isoformat(),
                str(document_ids or []),
                str(sources or []),
            ),
        )
        conn.commit()
        conv_id = cursor.lastrowid
        logger.info("Added conversation: id=%d", conv_id)
        return conv_id
    finally:
        conn.close()


def get_history(limit: int = 50) -> List[Dict[str, Any]]:
    """Return conversation history ordered by timestamp descending."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, question, answer, timestamp, document_ids, sources
            FROM conversations
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()