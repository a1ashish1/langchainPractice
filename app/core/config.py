"""
Configuration Management Module.

=== LANGCHAIN LEARNING NOTE ===
Every LangChain application needs configuration for:
  - Which LLM provider/model to use (e.g., OpenAI's gpt-4o-mini)
  - Embedding model selection (e.g., text-embedding-3-small)
  - RAG parameters: chunk size, overlap, top-k retrieval count
  - Vector store paths and settings
  - API keys (never hardcoded — always from environment)

This module uses Pydantic's BaseSettings to load configuration from
environment variables and .env files. This is a production best practice:
config is separate from code, secrets stay in the environment, and
validation happens at startup rather than at runtime failure.
=== END LEARNING NOTE ===
"""

from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

# Project root is two levels up from this file (app/core/config.py -> project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.

    Pydantic BaseSettings automatically reads from:
      1. Environment variables (highest priority)
      2. .env file (if present)
      3. Default values defined here (lowest priority)

    This gives us a clean, validated, typed configuration object.
    """

    # --- LLM Configuration ---
    openai_api_key: str = Field(
        default="",
        description="OpenAI API key. Required for LLM and embedding calls.",
    )
    llm_model_name: str = Field(
        default="gpt-4o-mini",
        description="Chat model to use for answer generation.",
    )
    llm_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature. Lower = more deterministic.",
    )

    # --- Embedding Configuration ---
    embedding_model_name: str = Field(
        default="text-embedding-3-small",
        description="OpenAI embedding model for vectorizing documents and queries.",
    )

    # --- RAG / Retrieval Configuration ---
    chunk_size: int = Field(
        default=1000,
        ge=100,
        le=10000,
        description="Max characters per document chunk. Affects retrieval granularity.",
    )
    chunk_overlap: int = Field(
        default=200,
        ge=0,
        description="Overlap between consecutive chunks to preserve context at boundaries.",
    )
    retrieval_top_k: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Number of most-relevant chunks to retrieve per query.",
    )

    # --- Path Configuration ---
    knowledge_base_dir: str = Field(
        default="data/knowledge_base",
        description="Directory containing source documents to ingest.",
    )
    vector_store_dir: str = Field(
        default="data/vectorstore",
        description="Directory where ChromaDB persists the vector index.",
    )

    # --- Application Configuration ---
    app_name: str = Field(default="Knowledge Assistant")
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")
    debug: bool = Field(default=False)

    # --- Optional: Conversation Memory ---
    enable_memory: bool = Field(
        default=True,
        description="Enable conversation memory for multi-turn context.",
    )
    memory_max_messages: int = Field(
        default=10,
        description="Max message pairs to retain in conversation memory.",
    )

    @field_validator("openai_api_key")
    @classmethod
    def validate_api_key(cls, v: str) -> str:
        if not v:
            raise ValueError(
                "OPENAI_API_KEY is required. Set it in your .env file or environment. "
                "Get a key at https://platform.openai.com/api-keys"
            )
        return v

    @property
    def knowledge_base_path(self) -> Path:
        """Resolved absolute path to the knowledge base directory."""
        path = Path(self.knowledge_base_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    @property
    def vector_store_path(self) -> Path:
        """Resolved absolute path to the vector store directory."""
        path = Path(self.vector_store_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    model_config = {
        "env_file": str(PROJECT_ROOT / ".env"),
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
        "extra": "ignore",
    }


# Singleton-style settings accessor. Import and call get_settings() to use.
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """
    Return the application settings singleton.

    On first call, this loads and validates all configuration. Subsequent
    calls return the cached instance. This pattern avoids re-reading the
    .env file on every access while still allowing test overrides.
    """
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """Reset cached settings. Useful in tests to force re-loading."""
    global _settings
    _settings = None
