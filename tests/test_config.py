"""Tests for configuration management."""

import os
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings, reset_settings


class TestSettings:
    """Test configuration loading and validation."""

    def test_settings_with_valid_api_key(self):
        """Settings should load successfully with a valid API key."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-key"}):
            settings = Settings(openai_api_key="sk-test-key")
            assert settings.openai_api_key == "sk-test-key"

    def test_settings_rejects_empty_api_key(self):
        """Settings should reject an empty API key."""
        with pytest.raises(ValidationError, match="OPENAI_API_KEY is required"):
            Settings(openai_api_key="")

    def test_default_model_settings(self):
        """Default model settings should be sensible."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            settings = Settings(openai_api_key="sk-test")
            assert settings.llm_model_name == "gpt-4o-mini"
            assert settings.embedding_model_name == "text-embedding-3-small"
            assert settings.llm_temperature == 0.2

    def test_chunk_size_validation(self):
        """Chunk size must be within valid bounds."""
        with pytest.raises(ValidationError):
            Settings(openai_api_key="sk-test", chunk_size=50)  # Below minimum of 100

    def test_chunk_size_upper_bound(self):
        """Chunk size must not exceed maximum."""
        with pytest.raises(ValidationError):
            Settings(openai_api_key="sk-test", chunk_size=20000)  # Above maximum

    def test_temperature_validation(self):
        """Temperature must be between 0 and 2."""
        with pytest.raises(ValidationError):
            Settings(openai_api_key="sk-test", llm_temperature=3.0)

    def test_knowledge_base_path_resolution(self):
        """knowledge_base_path should resolve to an absolute path."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            settings = Settings(openai_api_key="sk-test")
            assert settings.knowledge_base_path.is_absolute()

    def test_vector_store_path_resolution(self):
        """vector_store_path should resolve to an absolute path."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            settings = Settings(openai_api_key="sk-test")
            assert settings.vector_store_path.is_absolute()

    def test_custom_settings(self):
        """Settings should accept custom values."""
        settings = Settings(
            openai_api_key="sk-custom",
            llm_model_name="gpt-4",
            chunk_size=800,
            chunk_overlap=150,
            retrieval_top_k=5,
        )
        assert settings.llm_model_name == "gpt-4"
        assert settings.chunk_size == 800
        assert settings.chunk_overlap == 150
        assert settings.retrieval_top_k == 5


class TestGetSettings:
    """Test the settings singleton accessor."""

    def test_get_settings_returns_cached_instance(self):
        """get_settings should return the same instance on multiple calls."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            s1 = get_settings()
            s2 = get_settings()
            assert s1 is s2

    def test_reset_settings_clears_cache(self):
        """reset_settings should force re-loading on next get_settings call."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}):
            s1 = get_settings()
            reset_settings()
            s2 = get_settings()
            # They should be equal in value but different objects
            assert s1 is not s2
