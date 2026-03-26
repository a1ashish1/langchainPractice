#!/usr/bin/env python3
"""
Interactive Query CLI.

Usage:
    python scripts/query_cli.py

A simple command-line interface for asking questions against the
knowledge base. Useful for testing without starting the API server.

Type 'quit' or 'exit' to stop. Type 'clear' to reset conversation memory.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from app.core.config import get_settings
from app.core.logging import setup_logging, get_logger
from app.services.query_service import QueryService


def main() -> None:
    settings = get_settings()
    setup_logging(level=settings.log_level)
    logger = get_logger(__name__)

    print("\n" + "=" * 60)
    print("  KNOWLEDGE ASSISTANT — Interactive CLI")
    print("=" * 60)
    print(f"  Model: {settings.llm_model_name}")
    print(f"  Top-K: {settings.retrieval_top_k}")
    print("  Type 'quit' to exit, 'clear' to reset memory")
    print("=" * 60 + "\n")

    service = QueryService()
    session_id = "cli-session"

    while True:
        try:
            question = input("You: ").strip()

            if not question:
                continue
            if question.lower() in ("quit", "exit", "q"):
                print("\nGoodbye!")
                break
            if question.lower() == "clear":
                service.clear_memory(session_id)
                print("  [Memory cleared]\n")
                continue

            result = service.query(question=question, session_id=session_id)

            print(f"\nAssistant: {result['answer']}")

            if result.get("source_documents"):
                print(f"\n  Sources ({result['num_sources']}):")
                for src in result["source_documents"]:
                    print(f"    - {src['source_file']}")

            print()

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\n  Error: {e}\n")


if __name__ == "__main__":
    main()
