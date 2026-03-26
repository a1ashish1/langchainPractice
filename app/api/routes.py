"""
API Route Definitions.

=== LANGCHAIN LEARNING NOTE ===
These routes form the HTTP interface to our LangChain application.
In a real deployment, this API would be called by:
  - A web frontend (React, Next.js, etc.)
  - A Slack/Teams bot
  - Another microservice
  - A mobile app

The key routes mirror the two core operations of a RAG system:
  1. POST /api/ingest  — Build/rebuild the vector store (write path)
  2. POST /api/query   — Ask a question (read path)
  3. GET  /health      — Check service status

FastAPI automatically generates OpenAPI docs at /docs (Swagger UI)
and /redoc (ReDoc) — try visiting http://localhost:8000/docs after
starting the server.
=== END LEARNING NOTE ===
"""

import logging

from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_ingestion_service, get_query_service
from app.api.models import (
    ClearMemoryRequest,
    ClearMemoryResponse,
    ErrorResponse,
    HealthResponse,
    IngestionResponse,
    QueryRequest,
    QueryResponse,
)
from app.core.config import get_settings
from app.core.errors import (
    IngestionError,
    KnowledgeAssistantError,
    LLMProviderError,
    VectorStoreNotFoundError,
)
from app.services.ingestion_service import IngestionService
from app.services.query_service import QueryService

logger = logging.getLogger(__name__)

# Separate routers for logical grouping
health_router = APIRouter(tags=["Health"])
query_router = APIRouter(prefix="/api", tags=["Query"])
ingestion_router = APIRouter(prefix="/api", tags=["Ingestion"])
memory_router = APIRouter(prefix="/api", tags=["Memory"])


@health_router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Check if the service is running and the vector store is available.",
)
async def health_check() -> HealthResponse:
    settings = get_settings()
    vector_store_exists = settings.vector_store_path.exists()

    return HealthResponse(
        status="healthy",
        app_name=settings.app_name,
        version="1.0.0",
        vector_store_ready=vector_store_exists,
    )


@query_router.post(
    "/query",
    response_model=QueryResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal error"},
        503: {"model": ErrorResponse, "description": "Vector store not ready"},
    },
    summary="Ask a Question",
    description="Submit a question to the knowledge assistant. "
    "The system retrieves relevant documents and generates a grounded answer.",
)
async def query(
    request: QueryRequest,
    query_service: QueryService = Depends(get_query_service),
) -> QueryResponse:
    try:
        result = query_service.query(
            question=request.question,
            session_id=request.session_id,
        )
        return QueryResponse(**result)

    except VectorStoreNotFoundError as e:
        raise HTTPException(status_code=503, detail={"error": e.message, "detail": e.detail})
    except LLMProviderError as e:
        raise HTTPException(status_code=502, detail={"error": e.message, "detail": e.detail})
    except KnowledgeAssistantError as e:
        raise HTTPException(status_code=400, detail={"error": e.message, "detail": e.detail})
    except Exception as e:
        logger.exception("Unexpected error processing query")
        raise HTTPException(status_code=500, detail={"error": "Internal server error"})


@ingestion_router.post(
    "/ingest",
    response_model=IngestionResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
    summary="Ingest Documents",
    description="Trigger document ingestion: load, split, embed, and store in vector DB.",
)
async def ingest(
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> IngestionResponse:
    try:
        result = ingestion_service.run(clear_existing=True)
        return IngestionResponse(**result)

    except IngestionError as e:
        raise HTTPException(status_code=400, detail={"error": e.message, "detail": e.detail})
    except Exception as e:
        logger.exception("Unexpected error during ingestion")
        raise HTTPException(status_code=500, detail={"error": "Internal server error"})


@memory_router.post(
    "/memory/clear",
    response_model=ClearMemoryResponse,
    summary="Clear Conversation Memory",
    description="Clear the conversation history for a specific session.",
)
async def clear_memory(
    request: ClearMemoryRequest,
    query_service: QueryService = Depends(get_query_service),
) -> ClearMemoryResponse:
    query_service.clear_memory(request.session_id)
    return ClearMemoryResponse(
        status="cleared",
        session_id=request.session_id,
    )
