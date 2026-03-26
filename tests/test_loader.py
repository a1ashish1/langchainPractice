"""Tests for the document loading module."""

from pathlib import Path

import pytest

from app.ingestion.loader import get_supported_extensions, load_documents


class TestLoadDocuments:
    """Test document loading from filesystem."""

    def test_loads_markdown_files(self, knowledge_base_dir: Path):
        """Should load .md files from the knowledge base."""
        docs = load_documents(knowledge_base_dir)
        md_docs = [d for d in docs if d.metadata.get("file_type") == ".md"]
        assert len(md_docs) > 0

    def test_loads_text_files(self, knowledge_base_dir: Path):
        """Should load .txt files from the knowledge base."""
        docs = load_documents(knowledge_base_dir)
        txt_docs = [d for d in docs if d.metadata.get("file_type") == ".txt"]
        assert len(txt_docs) > 0

    def test_adds_source_metadata(self, knowledge_base_dir: Path):
        """Each document should have source file metadata."""
        docs = load_documents(knowledge_base_dir)
        for doc in docs:
            assert "source_file" in doc.metadata
            assert "source_path" in doc.metadata
            assert "file_type" in doc.metadata

    def test_raises_on_missing_directory(self, tmp_path: Path):
        """Should raise FileNotFoundError for non-existent directory."""
        fake_path = tmp_path / "nonexistent"
        with pytest.raises(FileNotFoundError):
            load_documents(fake_path)

    def test_returns_empty_for_no_supported_files(self, tmp_path: Path):
        """Should return empty list if no supported files exist."""
        empty_dir = tmp_path / "empty_kb"
        empty_dir.mkdir()
        (empty_dir / "unsupported.csv").write_text("a,b,c\n1,2,3")

        docs = load_documents(empty_dir)
        assert docs == []

    def test_document_content_not_empty(self, knowledge_base_dir: Path):
        """Loaded documents should have non-empty content."""
        docs = load_documents(knowledge_base_dir)
        for doc in docs:
            assert len(doc.page_content.strip()) > 0


class TestGetSupportedExtensions:
    """Test supported file extension listing."""

    def test_includes_markdown(self):
        assert ".md" in get_supported_extensions()

    def test_includes_text(self):
        assert ".txt" in get_supported_extensions()

    def test_includes_pdf(self):
        assert ".pdf" in get_supported_extensions()
