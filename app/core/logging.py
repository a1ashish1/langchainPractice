"""
Structured Logging Setup.

=== LANGCHAIN LEARNING NOTE ===
Observability is critical in LLM applications because:
  - LLM calls are non-deterministic — you need logs to debug unexpected outputs.
  - Retrieval quality directly affects answer quality — log what was retrieved.
  - Latency varies significantly — log timing for each stage.
  - Token usage maps directly to cost — track it.

This module sets up structured JSON logging for production and
human-readable logging for local development. In a real production
system, you'd also integrate LangSmith, LangFuse, or OpenTelemetry
for full tracing of LangChain operations.
=== END LEARNING NOTE ===
"""

import logging
import sys
from typing import Optional

_configured = False


def setup_logging(level: str = "INFO", json_format: bool = False) -> None:
    """
    Configure application-wide logging.

    Args:
        level: Log level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        json_format: If True, output structured JSON logs (for production).
                     If False, output human-readable logs (for development).
    """
    global _configured
    if _configured:
        return

    log_level = getattr(logging, level.upper(), logging.INFO)

    if json_format:
        fmt = (
            '{"timestamp":"%(asctime)s","level":"%(levelname)s",'
            '"module":"%(name)s","message":"%(message)s"}'
        )
    else:
        fmt = "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s"

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(log_level)
    handler.setFormatter(logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S"))

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Remove existing handlers to avoid duplicates
    root_logger.handlers.clear()
    root_logger.addHandler(handler)

    # Quiet down noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    _configured = True


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Get a named logger instance.

    Usage:
        logger = get_logger(__name__)
        logger.info("Processing query", extra={"query": user_query})
    """
    return logging.getLogger(name or "app")


def reset_logging() -> None:
    """Reset logging state. Useful in tests."""
    global _configured
    _configured = False
