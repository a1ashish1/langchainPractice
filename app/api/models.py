"""
API Request and Response Models (Pydantic).

=== LANGCHAIN LEARNING NOTE ===
While not a LangChain concept itself, Pydantic models are deeply integrated
into the LangChain ecosystem. LangChain uses Pydantic for:
  - Tool definitions (function calling)
  - Output parsers (PydanticOutputParser)
  - Structured output from LLMs
  - Configuration validation

Here we use Pydantic to define our API contract — what clients send to us
and what we send back. This gives us:
  - Automatic request validation (FastAPI generates 422 errors for bad input)
  - Self-documenting API (Pydantic models appear in OpenAPI/Swagger docs)
  - Type safety throughout the codebase
=== END LEARNING NOTE ===
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The question to ask the knowledge assistant.",
        examples=["What is LangChain?", "How does RAG work?"],
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Optional session ID for conversation memory. "
        "Send the same ID across requests to maintain context.",
        examples=["session-123"],
    )


class SourceDocument(BaseModel):
    """A source document referenced in the answer."""

    source_file: str = Field(description="Name of the source file")
    content_preview: str = Field(description="Preview of the relevant content")


class QueryResponse(BaseModel):
    """Response body from the /query endpoint."""

    answer: str = Field(description="The generated answer")
    source_documents: List[SourceDocument] = Field(
        default_factory=list,
        description="Source documents used to generate the answer",
    )
    num_sources: int = Field(description="Number of source documents retrieved")
    session_id: Optional[str] = Field(
        default=None,
        description="Session ID (echoed back if provided)",
    )


class IngestionResponse(BaseModel):
    """Response body from the /ingest endpoint."""

    status: str = Field(description="Ingestion status")
    documents_loaded: int = Field(description="Number of documents loaded")
    chunks_created: int = Field(description="Number of chunks created")
    chunk_size: int = Field(description="Chunk size used")
    chunk_overlap: int = Field(description="Chunk overlap used")
    embedding_model: str = Field(description="Embedding model used")
    vector_store_path: str = Field(description="Path to vector store")


class HealthResponse(BaseModel):
    """Response body from the /health endpoint."""

    status: str = Field(description="Service status", examples=["healthy"])
    app_name: str = Field(description="Application name")
    version: str = Field(description="Application version")
    vector_store_ready: bool = Field(description="Whether the vector store exists")


class ErrorResponse(BaseModel):
    """Standard error response body."""

    error: str = Field(description="Error message")
    detail: Optional[str] = Field(default=None, description="Additional error details")


class ClearMemoryRequest(BaseModel):
    """Request to clear conversation memory for a session."""

    session_id: str = Field(
        ...,
        min_length=1,
        description="Session ID whose memory should be cleared.",
    )


class ClearMemoryResponse(BaseModel):
    """Response from clearing conversation memory."""

    status: str = Field(description="Operation status")
    session_id: str = Field(description="Session ID that was cleared")
