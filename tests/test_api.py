"""Tests for the API endpoints."""

import os
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_query_service, get_ingestion_service
from app.main import create_app


@pytest.fixture
def mock_query_service():
    """Create a mock query service."""
    service = MagicMock()
    service.query.return_value = {
        "answer": "LangChain is a framework for building LLM applications.",
        "source_documents": [
            {
                "source_file": "langchain.md",
                "content_preview": "LangChain is a framework...",
            }
        ],
        "num_sources": 1,
        "session_id": None,
    }
    return service


@pytest.fixture
def mock_ingestion_service():
    """Create a mock ingestion service."""
    service = MagicMock()
    service.run.return_value = {
        "documents_loaded": 5,
        "chunks_created": 20,
        "chunk_size": 1000,
        "chunk_overlap": 200,
        "embedding_model": "text-embedding-3-small",
        "vector_store_path": "/tmp/vectorstore",
        "status": "success",
    }
    return service


@pytest.fixture
def client(mock_query_service, mock_ingestion_service):
    """Create a test client with mocked dependencies."""
    with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-key"}):
        app = create_app()
        app.dependency_overrides[get_query_service] = lambda: mock_query_service
        app.dependency_overrides[get_ingestion_service] = lambda: mock_ingestion_service
        yield TestClient(app)
        app.dependency_overrides.clear()


class TestHealthEndpoint:
    """Test the health check endpoint."""

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_structure(self, client):
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert "app_name" in data
        assert "version" in data
        assert "vector_store_ready" in data

    def test_health_status_healthy(self, client):
        response = client.get("/health")
        assert response.json()["status"] == "healthy"


class TestQueryEndpoint:
    """Test the query endpoint."""

    def test_query_returns_200(self, client):
        response = client.post("/api/query", json={"question": "What is LangChain?"})
        assert response.status_code == 200

    def test_query_response_structure(self, client):
        response = client.post("/api/query", json={"question": "What is LangChain?"})
        data = response.json()
        assert "answer" in data
        assert "source_documents" in data
        assert "num_sources" in data

    def test_query_returns_answer(self, client):
        response = client.post("/api/query", json={"question": "What is LangChain?"})
        data = response.json()
        assert "LangChain" in data["answer"]

    def test_query_with_session_id(self, client):
        response = client.post(
            "/api/query",
            json={"question": "What is LangChain?", "session_id": "test-session"},
        )
        assert response.status_code == 200

    def test_query_rejects_empty_question(self, client):
        response = client.post("/api/query", json={"question": ""})
        assert response.status_code == 422  # Pydantic validation error

    def test_query_rejects_missing_question(self, client):
        response = client.post("/api/query", json={})
        assert response.status_code == 422


class TestIngestionEndpoint:
    """Test the ingestion endpoint."""

    def test_ingest_returns_200(self, client):
        response = client.post("/api/ingest")
        assert response.status_code == 200

    def test_ingest_response_structure(self, client):
        response = client.post("/api/ingest")
        data = response.json()
        assert "status" in data
        assert "documents_loaded" in data
        assert "chunks_created" in data
        assert data["status"] == "success"


class TestMemoryEndpoint:
    """Test the memory clear endpoint."""

    def test_clear_memory_returns_200(self, client):
        response = client.post(
            "/api/memory/clear",
            json={"session_id": "test-session"},
        )
        assert response.status_code == 200

    def test_clear_memory_response(self, client):
        response = client.post(
            "/api/memory/clear",
            json={"session_id": "test-session"},
        )
        data = response.json()
        assert data["status"] == "cleared"
        assert data["session_id"] == "test-session"

    def test_clear_memory_rejects_empty_session(self, client):
        response = client.post("/api/memory/clear", json={"session_id": ""})
        assert response.status_code == 422


class TestOpenAPIDocs:
    """Test that API documentation is generated."""

    def test_openapi_schema_available(self, client):
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        assert "paths" in schema
        assert "/health" in schema["paths"]
        assert "/api/query" in schema["paths"]
