"""Pydantic request/response schemas for the FastAPI backend."""

from typing import List, Optional, Any
from pydantic import BaseModel, Field


# --- Upload schemas ---

class UploadResponse(BaseModel):
    document_id: int
    filename: str
    status: str
    chunk_count: int
    total_chunks: int
    total_pages: int
    message: str


# --- Ask schemas ---

class SourceReference(BaseModel):
    document_name: str
    page_number: int
    chunk_text: str
    similarity: Optional[float] = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question to ask")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceReference]
    conversation_id: int


# --- Document schemas ---

class DocumentInfo(BaseModel):
    id: int
    filename: str
    original_name: str
    upload_timestamp: str
    chunk_count: int
    vector_count: int
    status: str
    file_size: int


# --- History schemas ---

class ConversationEntry(BaseModel):
    id: int
    question: str
    answer: str
    timestamp: str
    document_ids: List[int]
    sources: List[dict]


# --- Health schema ---

class HealthResponse(BaseModel):
    status: str
    database: str
    documents: int


# --- Query schemas ---

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, description="Question to ask about uploaded documents")


class QueryChunk(BaseModel):
    chunk_id: str
    document_name: str
    page_number: int
    chunk_text: str
    similarity: Optional[float] = None


class QueryResponse(BaseModel):
    question: str
    total_results: int
    retrieved_chunks: List[QueryChunk]


# --- Evaluation schemas ---

class EvaluateRequest(BaseModel):
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve per question")


class EvaluateChunkResult(BaseModel):
    question: str
    retrieved_chunk_ids: List[str]
    retrieved_pages: List[int]
    relevant_chunk_ids: List[int]
    relevant_pages: List[int]
    hit: bool
    precision: float
    reciprocal_rank: float


class EvaluateResponse(BaseModel):
    total_questions: int
    successful_hits: int
    hit_at_5: float
    precision_at_5: float
    mrr: float
    results: List[EvaluateChunkResult]


# --- Answer schemas ---

class AnswerSource(BaseModel):
    document_name: str
    page_number: int
    chunk_id: str


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, description="Question to ask about uploaded documents")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")


class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: List[AnswerSource]
    status: str