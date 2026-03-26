# ============================================================
# LangChain Knowledge Assistant — Makefile
# ============================================================
# Quick reference:
#   make install   — Install dependencies
#   make ingest    — Build the vector store from documents
#   make run       — Start the API server
#   make test      — Run unit tests
#   make lint      — Check code quality
#   make format    — Auto-format code
#   make clean     — Remove generated files
# ============================================================

.PHONY: install ingest run test lint format clean help

# Default Python — override with: make run PYTHON=python3.12
PYTHON ?= python3

help: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install Python dependencies
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	@echo ""
	@echo "✓ Dependencies installed. Next steps:"
	@echo "  1. Copy .env.example to .env and add your OPENAI_API_KEY"
	@echo "  2. Run 'make ingest' to build the vector store"
	@echo "  3. Run 'make run' to start the server"

ingest: ## Ingest documents and build the vector store
	$(PYTHON) scripts/ingest.py

run: ## Start the FastAPI server (development mode with auto-reload)
	$(PYTHON) -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

run-prod: ## Start the server in production mode
	$(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2

cli: ## Start the interactive CLI query interface
	$(PYTHON) scripts/query_cli.py

test: ## Run unit tests with coverage
	$(PYTHON) -m pytest tests/ -v --tb=short

test-cov: ## Run tests with coverage report
	$(PYTHON) -m pytest tests/ -v --cov=app --cov-report=term-missing --tb=short

lint: ## Check code quality with ruff
	$(PYTHON) -m ruff check app/ tests/ scripts/

format: ## Auto-format code with ruff
	$(PYTHON) -m ruff format app/ tests/ scripts/
	$(PYTHON) -m ruff check --fix app/ tests/ scripts/

clean: ## Remove generated files (vector store, caches, etc.)
	rm -rf data/vectorstore
	rm -rf __pycache__ app/__pycache__ tests/__pycache__
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "✓ Cleaned generated files"

clean-all: clean ## Remove everything including installed packages
	rm -rf .venv
	@echo "✓ Cleaned all generated files and virtual environment"

check: lint test ## Run linting and tests
	@echo "✓ All checks passed"
