"""
Text Splitting Module.

=== LANGCHAIN LEARNING NOTE ===
Text Splitting is one of the most important (and underrated) steps in RAG.

Why split?
  LLMs have context windows (token limits). Embedding models work best on
  focused, coherent chunks of text. If you embed an entire 50-page document
  as one vector, the embedding becomes a vague average of everything in it.
  Smaller, focused chunks produce sharper embeddings and better retrieval.

Key parameters:
  - chunk_size: Maximum characters per chunk. Smaller = more precise
    retrieval but more chunks to search. Larger = more context per chunk
    but less precise matching. 500-1500 chars is a common range.

  - chunk_overlap: Characters shared between consecutive chunks. This
    prevents losing context at chunk boundaries. If a sentence straddles
    two chunks, overlap ensures both chunks contain it. 10-20% of
    chunk_size is typical.

RecursiveCharacterTextSplitter is the recommended default because it:
  1. Tries to split on paragraphs first (\n\n)
  2. Falls back to sentences (\n)
  3. Then to words (" ")
  4. Then to characters
  This preserves semantic coherence better than naive fixed-size splitting.
=== END LEARNING NOTE ===
"""

import logging

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


def create_text_splitter(
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> RecursiveCharacterTextSplitter:
    """
    Create a configured text splitter.

    Args:
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Characters of overlap between chunks.

    Returns:
        A RecursiveCharacterTextSplitter instance.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        # Separators ordered by preference — split on larger boundaries first
        separators=["\n\n", "\n", ". ", " ", ""],
        is_separator_regex=False,
    )


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """
    Split documents into smaller chunks for embedding.

    Each output chunk retains the metadata from its parent document,
    so we can trace every retrieved chunk back to its source file.

    Args:
        documents: List of loaded Document objects.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        List of chunked Document objects with preserved metadata.
    """
    if not documents:
        logger.warning("No documents to split")
        return []

    splitter = create_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)

    logger.info(
        "Split %d document(s) into %d chunk(s) (size=%d, overlap=%d)",
        len(documents),
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks
