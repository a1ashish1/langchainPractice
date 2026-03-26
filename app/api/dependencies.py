"""
FastAPI Dependency Injection.

=== LANGCHAIN LEARNING NOTE ===
FastAPI's dependency injection system lets us provide shared service
instances to route handlers. This is important because:
  - The QueryService loads the vector store once and reuses it
  - The IngestionService accesses shared configuration
  - Dependencies can be overridden in tests (swap real services for mocks)

This pattern keeps route handlers thin — they receive pre-configured
services and focus on HTTP concerns (validation, response formatting).
=== END LEARNING NOTE ===
"""

from functools import lru_cache

from app.services.ingestion_service import IngestionService
from app.services.query_service import QueryService


@lru_cache(maxsize=1)
def get_query_service() -> QueryService:
    """
    Provide a singleton QueryService instance.

    lru_cache ensures only one instance is created. The service lazily
    initializes the vector store on first query, so creating it here
    is cheap.
    """
    return QueryService()


@lru_cache(maxsize=1)
def get_ingestion_service() -> IngestionService:
    """Provide a singleton IngestionService instance."""
    return IngestionService()
