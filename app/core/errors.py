"""
Custom Exception Hierarchy and Error Handling.

=== LANGCHAIN LEARNING NOTE ===
LLM applications have unique failure modes beyond typical web apps:
  - API key invalid or expired
  - Rate limiting from the LLM provider
  - Vector store not initialized (forgot to run ingestion)
  - Empty knowledge base (no documents to search)
  - Context window exceeded (too many retrieved chunks)
  - Model returned unparseable output

A well-defined exception hierarchy lets us handle each failure mode
with appropriate HTTP status codes and user-friendly error messages,
rather than leaking internal errors to the client.
=== END LEARNING NOTE ===
"""

from typing import Optional


class KnowledgeAssistantError(Exception):
    """Base exception for all application errors."""

    def __init__(self, message: str, detail: Optional[str] = None):
        self.message = message
        self.detail = detail
        super().__init__(self.message)


class ConfigurationError(KnowledgeAssistantError):
    """Raised when required configuration is missing or invalid."""

    pass


class IngestionError(KnowledgeAssistantError):
    """Raised when document ingestion fails."""

    pass


class VectorStoreError(KnowledgeAssistantError):
    """Raised when the vector store is unavailable or corrupted."""

    pass


class VectorStoreNotFoundError(VectorStoreError):
    """Raised when the vector store has not been built yet."""

    def __init__(self) -> None:
        super().__init__(
            message="Vector store not found. Run ingestion first.",
            detail="Execute 'make ingest' or 'python scripts/ingest.py' to build the vector index.",
        )


class EmptyKnowledgeBaseError(IngestionError):
    """Raised when no documents are found in the knowledge base directory."""

    def __init__(self, path: str) -> None:
        super().__init__(
            message=f"No documents found in knowledge base: {path}",
            detail="Add .md, .txt, or .pdf files to the knowledge_base directory.",
        )


class LLMProviderError(KnowledgeAssistantError):
    """Raised when the LLM provider returns an error."""

    pass


class QueryError(KnowledgeAssistantError):
    """Raised when query processing fails."""

    pass
