"""
FastAPI Application Entry Point.

=== LANGCHAIN LEARNING NOTE ===
This is the HTTP server that wraps our LangChain application. FastAPI
was chosen because:
  - Automatic OpenAPI documentation (visit /docs after starting)
  - Pydantic-native request/response validation
  - Async support for concurrent request handling
  - Production-proven and widely used with LangChain

The application lifecycle:
  1. On startup: Load config, set up logging, validate environment
  2. On each request: Route → Service → Chain → Response
  3. On shutdown: Clean up resources

Note: The LLM and vector store are lazily initialized on first query,
not at startup. This means the server starts fast and fails gracefully
if config is incomplete.
=== END LEARNING NOTE ===
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import health_router, ingestion_router, memory_router, query_router
from app.core.config import get_settings
from app.core.logging import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.

    Code before 'yield' runs on startup.
    Code after 'yield' runs on shutdown.
    """
    settings = get_settings()
    setup_logging(level=settings.log_level)

    logger = logging.getLogger(__name__)
    logger.info("Starting %s v1.0.0", settings.app_name)
    logger.info("LLM model: %s", settings.llm_model_name)
    logger.info("Embedding model: %s", settings.embedding_model_name)
    logger.info("Vector store path: %s", settings.vector_store_path)
    logger.info("Knowledge base path: %s", settings.knowledge_base_path)

    if not settings.vector_store_path.exists():
        logger.warning(
            "Vector store not found at %s. Run ingestion before querying.",
            settings.vector_store_path,
        )

    yield

    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """
    Application factory pattern.

    Creates and configures the FastAPI application. Using a factory
    function (instead of a module-level app) makes testing easier —
    each test can create a fresh app instance.
    """
    app = FastAPI(
        title="Knowledge Assistant",
        description=(
            "A RAG-powered Q&A system built with LangChain. "
            "Ingests documents, stores embeddings in a vector database, "
            "and answers questions grounded in your knowledge base."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS middleware — allows browser-based frontends to call this API
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register route groups
    app.include_router(health_router)
    app.include_router(query_router)
    app.include_router(ingestion_router)
    app.include_router(memory_router)

    return app


# The app instance used by Uvicorn: `uvicorn app.main:app`
app = create_app()
