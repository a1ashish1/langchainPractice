"""
Embedding and Vector Store Module.

=== LANGCHAIN LEARNING NOTE ===
This module handles two critical RAG concepts:

1. EMBEDDINGS
   An embedding model converts text into a dense numerical vector (e.g.,
   1536 dimensions for text-embedding-3-small). Semantically similar texts
   produce vectors that are close together in vector space. This is what
   makes semantic search possible — we can find relevant chunks by finding
   vectors near the query vector, even if they don't share exact keywords.

2. VECTOR STORES
   A vector store is a specialized database optimized for similarity search
   over embeddings. When you run a query:
     1. Query text → embedding vector (using the same embedding model)
     2. Vector store finds the k nearest stored vectors
     3. Returns the associated document chunks

   We use ChromaDB here because:
     - Runs fully locally (no external service needed)
     - Persists to disk (survives restarts)
     - Easy to set up and debug
     - Good for learning and prototyping

   In production, you might use Pinecone, Weaviate, pgvector, or Qdrant
   for better scalability and managed infrastructure.
=== END LEARNING NOTE ===
"""

import logging
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

logger = logging.getLogger(__name__)


def create_embeddings(model_name: str = "text-embedding-3-small") -> OpenAIEmbeddings:
    """
    Create an OpenAI embeddings instance.

    The embedding model is used both during ingestion (to embed document
    chunks) and during querying (to embed the user's question). It's
    essential to use the SAME model for both — vectors from different
    models are incompatible.

    Args:
        model_name: OpenAI embedding model identifier.

    Returns:
        Configured OpenAIEmbeddings instance.
    """
    return OpenAIEmbeddings(model=model_name)


def build_vector_store(
    chunks: list[Document],
    embeddings: OpenAIEmbeddings,
    persist_directory: Path,
) -> Chroma:
    """
    Build a ChromaDB vector store from document chunks.

    This is the core of the ingestion pipeline:
      1. Takes pre-split document chunks
      2. Generates an embedding vector for each chunk
      3. Stores vectors + metadata in ChromaDB on disk

    After this, the vector store can be loaded later for querying
    without re-embedding.

    Args:
        chunks: List of document chunks to embed and store.
        embeddings: The embedding model to use.
        persist_directory: Where to save the ChromaDB files.

    Returns:
        The populated Chroma vector store.
    """
    logger.info(
        "Building vector store with %d chunks at %s",
        len(chunks),
        persist_directory,
    )

    persist_directory.mkdir(parents=True, exist_ok=True)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_directory),
        collection_name="knowledge_base",
    )

    logger.info("Vector store built successfully with %d vectors", len(chunks))
    return vector_store


def load_vector_store(
    embeddings: OpenAIEmbeddings,
    persist_directory: Path,
) -> Chroma:
    """
    Load an existing ChromaDB vector store from disk.

    Used at query time — we don't re-embed documents on every query,
    we just load the pre-built index and search it.

    Args:
        embeddings: The same embedding model used during ingestion.
        persist_directory: Path to the saved ChromaDB files.

    Returns:
        The loaded Chroma vector store.

    Raises:
        FileNotFoundError: If the vector store directory doesn't exist.
    """
    if not persist_directory.exists():
        raise FileNotFoundError(
            f"Vector store not found at {persist_directory}. Run ingestion first."
        )

    logger.info("Loading vector store from %s", persist_directory)

    vector_store = Chroma(
        persist_directory=str(persist_directory),
        embedding_function=embeddings,
        collection_name="knowledge_base",
    )

    return vector_store
