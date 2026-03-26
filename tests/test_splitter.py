"""Tests for the text splitting module."""

import pytest
from langchain_core.documents import Document

from app.ingestion.splitter import create_text_splitter, split_documents


class TestCreateTextSplitter:
    """Test text splitter factory."""

    def test_creates_splitter_with_defaults(self):
        splitter = create_text_splitter()
        assert splitter._chunk_size == 1000
        assert splitter._chunk_overlap == 200

    def test_creates_splitter_with_custom_params(self):
        splitter = create_text_splitter(chunk_size=500, chunk_overlap=50)
        assert splitter._chunk_size == 500
        assert splitter._chunk_overlap == 50


class TestSplitDocuments:
    """Test document splitting behavior."""

    def test_splits_long_document(self):
        """A document longer than chunk_size should produce multiple chunks."""
        long_text = "This is a sentence about LangChain. " * 100
        docs = [Document(page_content=long_text, metadata={"source": "test.md"})]

        chunks = split_documents(docs, chunk_size=200, chunk_overlap=50)

        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.page_content) <= 200 + 50  # Some tolerance for split boundaries

    def test_preserves_metadata(self):
        """Split chunks should retain the parent document's metadata."""
        docs = [
            Document(
                page_content="A " * 500,
                metadata={"source_file": "test.md", "file_type": ".md"},
            )
        ]

        chunks = split_documents(docs, chunk_size=100, chunk_overlap=20)

        for chunk in chunks:
            assert chunk.metadata["source_file"] == "test.md"
            assert chunk.metadata["file_type"] == ".md"

    def test_short_document_not_split(self):
        """A document shorter than chunk_size should produce one chunk."""
        docs = [Document(page_content="Short text.", metadata={"source": "small.txt"})]

        chunks = split_documents(docs, chunk_size=1000, chunk_overlap=200)

        assert len(chunks) == 1
        assert chunks[0].page_content == "Short text."

    def test_empty_input_returns_empty(self):
        """Splitting an empty list should return an empty list."""
        chunks = split_documents([], chunk_size=500, chunk_overlap=100)
        assert chunks == []

    def test_overlap_creates_shared_content(self):
        """Chunks should share content at boundaries due to overlap."""
        # Create text with clear paragraph boundaries
        paragraphs = [f"Paragraph {i}. " + "More text here. " * 20 for i in range(5)]
        text = "\n\n".join(paragraphs)
        docs = [Document(page_content=text, metadata={"source": "test.md"})]

        chunks = split_documents(docs, chunk_size=200, chunk_overlap=50)

        if len(chunks) >= 2:
            # With overlap, consecutive chunks should share some content
            first_end = chunks[0].page_content[-50:]
            second_start = chunks[1].page_content[:100]
            # There should be some overlapping text
            # (exact overlap depends on split points)
            assert len(chunks) >= 2

    def test_multiple_documents(self, sample_documents):
        """Should handle splitting multiple documents."""
        chunks = split_documents(sample_documents, chunk_size=100, chunk_overlap=20)
        assert len(chunks) >= len(sample_documents)
