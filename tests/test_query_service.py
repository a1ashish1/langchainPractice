"""Tests for the query service."""

import os
from unittest.mock import MagicMock, patch

import pytest

from app.core.errors import QueryError, VectorStoreNotFoundError
from app.services.query_service import ConversationMemory, QueryService


class TestConversationMemory:
    """Test the conversation memory implementation."""

    def test_empty_memory(self):
        memory = ConversationMemory()
        assert memory.is_empty
        assert memory.get_langchain_messages() == []

    def test_add_exchange(self):
        memory = ConversationMemory()
        memory.add_exchange("What is LangChain?", "LangChain is a framework.")
        assert not memory.is_empty
        messages = memory.get_langchain_messages()
        assert len(messages) == 2

    def test_max_messages_limit(self):
        """Memory should trim old messages beyond the limit."""
        memory = ConversationMemory(max_messages=2)
        memory.add_exchange("Q1", "A1")
        memory.add_exchange("Q2", "A2")
        memory.add_exchange("Q3", "A3")

        messages = memory.get_langchain_messages()
        # max_messages=2 means 2 pairs = 4 messages max
        assert len(messages) == 4

    def test_clear_memory(self):
        memory = ConversationMemory()
        memory.add_exchange("Q", "A")
        assert not memory.is_empty

        memory.clear()
        assert memory.is_empty

    def test_history_text_format(self):
        memory = ConversationMemory()
        memory.add_exchange("What is RAG?", "RAG stands for...")
        text = memory.get_history_text()
        assert "User: What is RAG?" in text
        assert "Assistant: RAG stands for..." in text

    def test_empty_history_text(self):
        memory = ConversationMemory()
        assert "No previous conversation" in memory.get_history_text()


class TestQueryService:
    """Test the query service layer."""

    def test_rejects_empty_question(self, mock_settings):
        """Should raise QueryError for empty questions."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            service = QueryService(settings=mock_settings)
            with pytest.raises(QueryError, match="cannot be empty"):
                service.query("")

    def test_rejects_whitespace_question(self, mock_settings):
        """Should reject whitespace-only questions."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            service = QueryService(settings=mock_settings)
            with pytest.raises(QueryError, match="cannot be empty"):
                service.query("   ")

    def test_raises_when_vector_store_missing(self, mock_settings, tmp_path):
        """Should raise VectorStoreNotFoundError if vector store doesn't exist."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            mock_settings.vector_store_dir = str(tmp_path / "nonexistent")
            service = QueryService(settings=mock_settings)
            with pytest.raises(VectorStoreNotFoundError):
                service.query("What is LangChain?")

    def test_clear_memory_no_error_for_unknown_session(self, mock_settings):
        """Clearing memory for unknown session should not raise."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            service = QueryService(settings=mock_settings)
            service.clear_memory("nonexistent-session")  # Should not raise
