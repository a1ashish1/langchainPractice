"""
Ingestion Service — Orchestrates the Document Ingestion Pipeline.

=== LANGCHAIN LEARNING NOTE ===
The ingestion pipeline is the "write" side of RAG. It runs BEFORE any
queries, transforming raw documents into searchable vectors:

  Raw Files → Load → Split → Embed → Store in Vector DB

This service orchestrates those steps, acting as the single entry point
for ingestion. Separating orchestration (this service) from individual
steps (loader, splitter, embedder) follows the Single Responsibility
Principle and makes each piece independently testable and swappable.

When to re-ingest:
  - New documents added to the knowledge base
  - Documents modified or deleted
  - Chunk size or overlap settings changed
  - Embedding model changed (vectors from different models are incompatible)
=== END LEARNING NOTE ===
"""

import logging
import shutil
from pathlib import Path

from app.core.config import get_settings
from app.core.errors import EmptyKnowledgeBaseError, IngestionError
from app.ingestion.embedder import build_vector_store, create_embeddings
from app.ingestion.loader import load_documents
from app.ingestion.splitter import split_documents

logger = logging.getLogger(__name__)


class IngestionService:
    """
    Orchestrates the full document ingestion pipeline.

    Responsibilities:
      1. Load documents from the knowledge base directory
      2. Split them into chunks
      3. Generate embeddings and store in the vector database
      4. Report ingestion statistics
    """

    def __init__(self) -> None:
        self.settings = get_settings()

    def run(self, clear_existing: bool = True) -> dict:
        """
        Execute the complete ingestion pipeline.

        Args:
            clear_existing: If True, delete existing vector store before ingestion.
                          This ensures a clean rebuild. Set to False for incremental
                          ingestion (advanced use case).

        Returns:
            Dict with ingestion statistics.

        Raises:
            EmptyKnowledgeBaseError: If no documents found.
            IngestionError: If any step fails.
        """
        kb_path = self.settings.knowledge_base_path
        vs_path = self.settings.vector_store_path

        logger.info("Starting ingestion pipeline")
        logger.info("Knowledge base: %s", kb_path)
        logger.info("Vector store: %s", vs_path)

        # Step 1: Optionally clear existing vector store
        if clear_existing and vs_path.exists():
            logger.info("Clearing existing vector store at %s", vs_path)
            shutil.rmtree(vs_path)

        # Step 2: Load documents
        try:
            documents = load_documents(kb_path)
        except FileNotFoundError as e:
            raise IngestionError(
                message="Knowledge base directory not found",
                detail=str(e),
            ) from e

        if not documents:
            raise EmptyKnowledgeBaseError(str(kb_path))

        # Step 3: Split into chunks
        chunks = split_documents(
            documents=documents,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

        if not chunks:
            raise IngestionError(
                message="Document splitting produced no chunks",
                detail="Check your chunk_size and chunk_overlap settings.",
            )

        # Step 4: Create embeddings and build vector store
        embeddings = create_embeddings(model_name=self.settings.embedding_model_name)

        try:
            vector_store = build_vector_store(
                chunks=chunks,
                embeddings=embeddings,
                persist_directory=vs_path,
            )
        except Exception as e:
            raise IngestionError(
                message="Failed to build vector store",
                detail=str(e),
            ) from e

        # Step 5: Report results
        stats = {
            "documents_loaded": len(documents),
            "chunks_created": len(chunks),
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "embedding_model": self.settings.embedding_model_name,
            "vector_store_path": str(vs_path),
            "status": "success",
        }

        logger.info("Ingestion complete: %s", stats)
        return stats
