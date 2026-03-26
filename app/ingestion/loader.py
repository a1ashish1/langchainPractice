"""
Document Loading Module.

=== LANGCHAIN LEARNING NOTE ===
Document Loaders are the entry point of any RAG pipeline. They transform
raw files (Markdown, text, PDF, HTML, etc.) into LangChain's Document
objects — a simple container with two fields:
  - page_content: str — the actual text
  - metadata: dict — source info (filename, page number, etc.)

LangChain provides 100+ loaders for different data sources. Here we use:
  - TextLoader: for .txt files
  - UnstructuredMarkdownLoader: for .md files (preserves structure)
  - PyPDFLoader: for .pdf files (extracts text page by page)

Why separate loading from splitting?
  Loading is about *getting* text. Splitting is about *chunking* it for
  retrieval. Keeping them separate means you can swap loaders without
  changing your chunking strategy, and vice versa.
=== END LEARNING NOTE ===
"""

import logging
from pathlib import Path

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Maps file extensions to appropriate LangChain loaders.
# Each loader knows how to extract text from its file type.
LOADER_MAPPING: dict[str, type] = {
    ".txt": TextLoader,
    ".md": UnstructuredMarkdownLoader,
    ".pdf": PyPDFLoader,
}


def load_documents(knowledge_base_path: Path) -> list[Document]:
    """
    Load all supported documents from the knowledge base directory.

    Walks through the directory, identifies file types, selects the
    appropriate LangChain loader, and returns a flat list of Document
    objects ready for splitting.

    Args:
        knowledge_base_path: Path to the directory containing source documents.

    Returns:
        List of LangChain Document objects with content and metadata.

    Raises:
        FileNotFoundError: If the knowledge base directory doesn't exist.
    """
    if not knowledge_base_path.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {knowledge_base_path}")

    all_documents: list[Document] = []

    for extension, loader_cls in LOADER_MAPPING.items():
        # Find all files with this extension
        files = list(knowledge_base_path.glob(f"**/*{extension}"))
        if not files:
            logger.debug("No %s files found in %s", extension, knowledge_base_path)
            continue

        logger.info("Loading %d %s file(s) from %s", len(files), extension, knowledge_base_path)

        for file_path in files:
            try:
                loader = loader_cls(str(file_path))
                docs = loader.load()

                # Enrich metadata with source information
                for doc in docs:
                    doc.metadata["source_file"] = file_path.name
                    doc.metadata["source_path"] = str(file_path)
                    doc.metadata["file_type"] = extension

                all_documents.extend(docs)
                logger.debug("Loaded %d document(s) from %s", len(docs), file_path.name)

            except Exception as e:
                logger.warning("Failed to load %s: %s", file_path, e)
                continue

    logger.info("Total documents loaded: %d", len(all_documents))
    return all_documents


def get_supported_extensions() -> list[str]:
    """Return list of supported file extensions."""
    return list(LOADER_MAPPING.keys())
