"""
Utility Functions.

General-purpose helpers used across the application.
"""

import time
from functools import wraps
from typing import Any, Callable

from app.core.logging import get_logger

logger = get_logger(__name__)


def timed(func: Callable) -> Callable:
    """
    Decorator that logs the execution time of a function.

    Useful for monitoring LLM call latency, retrieval time, and
    ingestion duration. In production, you'd send these to a metrics
    system (Prometheus, Datadog, etc.).
    """

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info("%s completed in %.2fs", func.__name__, elapsed)
        return result

    @wraps(func)
    async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = await func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info("%s completed in %.2fs", func.__name__, elapsed)
        return result

    import asyncio

    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    return wrapper


def truncate_text(text: str, max_length: int = 200) -> str:
    """Truncate text to max_length, adding ellipsis if truncated."""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."


def sanitize_question(question: str) -> str:
    """Clean and normalize a user question."""
    return question.strip()
