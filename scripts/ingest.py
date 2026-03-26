#!/usr/bin/env python3
"""
Document Ingestion CLI Script.

Usage:
    python scripts/ingest.py

This script runs the full ingestion pipeline:
  1. Loads documents from data/knowledge_base/
  2. Splits them into chunks
  3. Generates embeddings via OpenAI
  4. Stores vectors in ChromaDB at data/vectorstore/

Run this before starting the API server or querying.
Re-run whenever you add, modify, or remove documents.
"""

import sys
from pathlib import Path

# Add project root to path so we can import app modules
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from app.core.config import get_settings
from app.core.logging import setup_logging, get_logger
from app.services.ingestion_service import IngestionService


def main() -> None:
    settings = get_settings()
    setup_logging(level=settings.log_level)
    logger = get_logger(__name__)

    logger.info("=" * 60)
    logger.info("DOCUMENT INGESTION PIPELINE")
    logger.info("=" * 60)

    service = IngestionService()

    try:
        stats = service.run(clear_existing=True)

        logger.info("=" * 60)
        logger.info("INGESTION COMPLETE")
        logger.info("=" * 60)
        for key, value in stats.items():
            logger.info("  %s: %s", key, value)
        logger.info("=" * 60)
        logger.info("You can now start the server with: make run")

    except Exception as e:
        logger.error("Ingestion failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
