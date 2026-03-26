"""Tests for output parser models."""

import pytest
from pydantic import ValidationError

from app.chains.output_parsers import DocumentSummary, StructuredAnswer


class TestStructuredAnswer:
    """Test the structured answer Pydantic model."""

    def test_valid_structured_answer(self):
        """Should accept a valid structured answer."""
        answer = StructuredAnswer(
            answer="LangChain is a framework.",
            confidence="high",
            sources=["langchain.md"],
            follow_up_questions=["What are chains?"],
        )
        assert answer.answer == "LangChain is a framework."
        assert answer.confidence == "high"
        assert len(answer.sources) == 1

    def test_defaults_for_optional_fields(self):
        """Optional list fields should default to empty lists."""
        answer = StructuredAnswer(
            answer="Test answer",
            confidence="low",
        )
        assert answer.sources == []
        assert answer.follow_up_questions == []

    def test_requires_answer_field(self):
        """Should require the answer field."""
        with pytest.raises(ValidationError):
            StructuredAnswer(confidence="high")  # Missing 'answer'

    def test_requires_confidence_field(self):
        """Should require the confidence field."""
        with pytest.raises(ValidationError):
            StructuredAnswer(answer="test")  # Missing 'confidence'

    def test_serialization(self):
        """Should serialize to dict correctly."""
        answer = StructuredAnswer(
            answer="Test",
            confidence="medium",
            sources=["a.md", "b.txt"],
        )
        data = answer.model_dump()
        assert data["answer"] == "Test"
        assert data["confidence"] == "medium"
        assert len(data["sources"]) == 2


class TestDocumentSummary:
    """Test the document summary model."""

    def test_valid_summary(self):
        summary = DocumentSummary(
            title="LangChain Overview",
            key_points=["Framework for LLM apps", "Supports RAG"],
            topics=["AI", "LLMs"],
        )
        assert summary.title == "LangChain Overview"
        assert len(summary.key_points) == 2

    def test_requires_all_fields(self):
        with pytest.raises(ValidationError):
            DocumentSummary(title="Test")  # Missing key_points and topics
