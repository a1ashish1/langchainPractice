"""
Shared test fixtures and configuration.

=== TESTING LEARNING NOTE ===
conftest.py is a special pytest file that provides:
  - Fixtures shared across all test files
  - Test configuration
  - Hooks for setup/teardown

Our testing strategy:
  - Unit tests: Mock external services (OpenAI, ChromaDB)
  - No real API calls in tests — fast, deterministic, free
  - Use pytest fixtures for common setup
  - Test each layer independently
=== END TESTING NOTE ===
"""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.core.config import Settings, reset_settings


@pytest.fixture(autouse=True)
def _reset_config():
    """Reset the settings singleton before each test."""
    reset_settings()
    yield
    reset_settings()


@pytest.fixture
def mock_settings() -> Settings:
    """
    Create a test Settings instance with safe defaults.

    Uses a fake API key so tests don't require a real one.
    Points to a temporary directory for vector store.
    """
    with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-fake-key-for-testing"}):
        return Settings(
            openai_api_key="sk-test-fake-key-for-testing",
            llm_model_name="gpt-4o-mini",
            embedding_model_name="text-embedding-3-small",
            chunk_size=500,
            chunk_overlap=100,
            retrieval_top_k=3,
            knowledge_base_dir="data/knowledge_base",
            vector_store_dir="data/vectorstore",
            log_level="DEBUG",
        )


@pytest.fixture
def sample_documents():
    """Create sample LangChain Document objects for testing."""
    from langchain_core.documents import Document

    return [
        Document(
            page_content="LangChain is a framework for building LLM applications. "
            "It provides tools for prompt management, chains, and retrieval.",
            metadata={"source_file": "langchain.md", "file_type": ".md"},
        ),
        Document(
            page_content="Python is a versatile programming language used for web "
            "development, data science, and artificial intelligence.",
            metadata={"source_file": "python.md", "file_type": ".md"},
        ),
        Document(
            page_content="FastAPI is a modern web framework for building APIs with "
            "Python. It uses type hints for validation and generates "
            "OpenAPI documentation automatically.",
            metadata={"source_file": "fastapi.txt", "file_type": ".txt"},
        ),
    ]


@pytest.fixture
def knowledge_base_dir(tmp_path: Path) -> Path:
    """Create a temporary knowledge base with sample files."""
    kb_dir = tmp_path / "knowledge_base"
    kb_dir.mkdir()

    (kb_dir / "test-doc.md").write_text(
        "# Test Document\n\n"
        "This is a test document for unit testing.\n\n"
        "## Section 1\n\n"
        "LangChain provides abstractions for working with LLMs.\n\n"
        "## Section 2\n\n"
        "Vector stores enable semantic search over document embeddings.\n"
    )

    (kb_dir / "another-doc.txt").write_text(
        "Another test document.\n\n"
        "This document covers Python best practices.\n"
        "Always use type hints in your code.\n"
        "Write tests for critical functionality.\n"
    )

    return kb_dir


@pytest.fixture
def mock_llm():
    """Create a mock ChatOpenAI instance."""
    mock = MagicMock()
    mock.invoke.return_value = MagicMock(content="This is a test answer.")
    return mock


@pytest.fixture
def mock_embeddings():
    """Create a mock OpenAIEmbeddings instance."""
    mock = MagicMock()
    mock.embed_query.return_value = [0.1] * 1536
    mock.embed_documents.return_value = [[0.1] * 1536]
    return mock
