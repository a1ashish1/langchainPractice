"""Tests for the ingestion service."""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.core.errors import EmptyKnowledgeBaseError, IngestionError
from app.services.ingestion_service import IngestionService


class TestIngestionService:
    """Test the ingestion orchestration service."""

    def test_raises_on_empty_knowledge_base(self, tmp_path):
        """Should raise EmptyKnowledgeBaseError when no docs are found."""
        empty_kb = tmp_path / "empty_kb"
        empty_kb.mkdir()

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            with patch("app.services.ingestion_service.get_settings") as mock_settings:
                settings = MagicMock()
                settings.knowledge_base_path = empty_kb
                settings.vector_store_path = tmp_path / "vectorstore"
                settings.chunk_size = 1000
                settings.chunk_overlap = 200
                settings.embedding_model_name = "text-embedding-3-small"
                mock_settings.return_value = settings

                service = IngestionService()
                with pytest.raises(EmptyKnowledgeBaseError):
                    service.run()

    def test_raises_on_missing_knowledge_base_dir(self, tmp_path):
        """Should raise IngestionError when the KB directory doesn't exist."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            with patch("app.services.ingestion_service.get_settings") as mock_settings:
                settings = MagicMock()
                settings.knowledge_base_path = tmp_path / "nonexistent"
                settings.vector_store_path = tmp_path / "vectorstore"
                mock_settings.return_value = settings

                service = IngestionService()
                with pytest.raises(IngestionError, match="not found"):
                    service.run()

    @patch("app.services.ingestion_service.build_vector_store")
    @patch("app.services.ingestion_service.create_embeddings")
    @patch("app.services.ingestion_service.split_documents")
    @patch("app.services.ingestion_service.load_documents")
    def test_successful_ingestion_returns_stats(
        self,
        mock_load,
        mock_split,
        mock_embeddings,
        mock_build_vs,
        knowledge_base_dir,
        tmp_path,
    ):
        """Successful ingestion should return statistics."""
        from langchain_core.documents import Document

        mock_docs = [Document(page_content="test", metadata={"source": "test.md"})]
        mock_chunks = [Document(page_content="chunk", metadata={"source": "test.md"})]

        mock_load.return_value = mock_docs
        mock_split.return_value = mock_chunks
        mock_embeddings.return_value = MagicMock()
        mock_build_vs.return_value = MagicMock()

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            with patch("app.services.ingestion_service.get_settings") as mock_settings:
                settings = MagicMock()
                settings.knowledge_base_path = knowledge_base_dir
                settings.vector_store_path = tmp_path / "vectorstore"
                settings.chunk_size = 1000
                settings.chunk_overlap = 200
                settings.embedding_model_name = "text-embedding-3-small"
                mock_settings.return_value = settings

                service = IngestionService()
                stats = service.run(clear_existing=False)

                assert stats["status"] == "success"
                assert stats["documents_loaded"] == 1
                assert stats["chunks_created"] == 1
                mock_load.assert_called_once()
                mock_split.assert_called_once()
                mock_build_vs.assert_called_once()
