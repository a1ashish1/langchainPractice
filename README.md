# LangChain Knowledge Assistant

A production-ready RAG (Retrieval-Augmented Generation) application built with LangChain, FastAPI, and ChromaDB -- designed as a hands-on educational project for learning LangChain from the ground up.

---

## Table of Contents

- [What This Project Does](#what-this-project-does)
- [Why This Project Exists](#why-this-project-exists)
- [LangChain Concepts Demonstrated](#langchain-concepts-demonstrated)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Environment Variables](#environment-variables)
- [How Ingestion Works](#how-ingestion-works)
- [How Querying Works](#how-querying-works)
- [API Endpoints](#api-endpoints)
- [Example Requests](#example-requests)
- [Running Tests](#running-tests)
- [Code Quality](#code-quality)
- [Project Structure](#project-structure)
- [Docker Support](#docker-support)
- [Configuration Guide](#configuration-guide)
- [Extending the Project](#extending-the-project)
- [Troubleshooting](#troubleshooting)
- [Learning Resources](#learning-resources)
- [License](#license)

---

## What This Project Does

The Knowledge Assistant ingests a collection of documents (Markdown, plain text, PDF), splits them into chunks, embeds them into a ChromaDB vector store, and exposes a FastAPI service that answers natural-language questions grounded in those documents. Conversation memory allows multi-turn follow-up questions within a session.

In short: **you feed it documents, then ask it questions, and it answers using only the information in those documents**.

The included knowledge base ships with sample documents covering LangChain, Python best practices, FastAPI, RAG patterns, and deployment -- so you can start experimenting immediately after setup.

---

## Why This Project Exists

This project was built as a **learning vehicle for LangChain**. Rather than isolated code snippets, it demonstrates how LangChain components fit together inside a real, deployable application. The goals are:

1. **Learn by building** -- see every major LangChain concept wired into working code, not just documentation examples.
2. **Understand RAG end-to-end** -- from document loading through embedding, retrieval, prompt construction, LLM generation, and structured output.
3. **See production patterns** -- configuration management, error handling, structured logging, dependency injection, and testing applied to a LangChain project.
4. **Provide a starting point** -- fork this repository and swap in your own documents, models, or vector stores to build your own knowledge assistant.

Every module contains `LANGCHAIN LEARNING NOTE` blocks that explain the concepts in context, so reading the source code doubles as a guided tutorial.

---

## LangChain Concepts Demonstrated

This project covers the following LangChain and LangChain-adjacent concepts:

| Concept | Where Used | What It Does |
|---|---|---|
| **ChatPromptTemplate** | `app/chains/prompts.py` | Constructs structured prompts with system/human message pairs and template variables |
| **PromptTemplate** | `app/chains/prompts.py` | Builds single-string prompts from templates with named placeholders |
| **LCEL (LangChain Expression Language)** | `app/chains/rag_chain.py` | Composes chain components using the `\|` pipe operator for declarative data flow |
| **RunnableParallel** | `app/chains/rag_chain.py` | Runs retrieval and passthrough branches simultaneously, merging results into a dict |
| **RunnablePassthrough** | `app/chains/rag_chain.py` | Forwards the user question unchanged alongside the retriever branch |
| **StrOutputParser** | `app/chains/rag_chain.py` | Extracts raw text from an `AIMessage` at the end of a chain |
| **PydanticOutputParser** | `app/chains/output_parsers.py` | Parses LLM output into typed Pydantic models for structured responses |
| **ChatOpenAI** | `app/services/query_service.py` | Wraps the OpenAI chat completions API as a LangChain chat model |
| **OpenAIEmbeddings** | `app/ingestion/embedder.py` | Converts text into vector embeddings via OpenAI's embedding models |
| **ChromaDB vector store** | `app/ingestion/embedder.py` | Stores and retrieves document embeddings with persistent local storage |
| **Retriever** | `app/chains/rag_chain.py` | Interface that fetches the top-k most relevant document chunks for a query |
| **TextLoader** | `app/ingestion/loader.py` | Loads plain `.txt` files as LangChain `Document` objects |
| **UnstructuredMarkdownLoader** | `app/ingestion/loader.py` | Loads `.md` files while preserving structure |
| **PyPDFLoader** | `app/ingestion/loader.py` | Loads `.pdf` files page-by-page |
| **RecursiveCharacterTextSplitter** | `app/ingestion/splitter.py` | Splits documents into overlapping chunks using a hierarchy of separators |
| **Conversation memory** | `app/services/query_service.py` | Maintains chat history per session for multi-turn context |

---

## Architecture

The system follows a clean layered architecture: an HTTP layer (FastAPI) delegates to service classes, which orchestrate LangChain components.

```
                        ┌─────────────────────┐
                        │      User / CLI     │
                        └──────────┬──────────┘
                                   │  HTTP / CLI
                        ┌──────────▼──────────┐
                        │   FastAPI (routes)   │
                        └──────────┬──────────┘
                                   │
                 ┌─────────────────┼─────────────────┐
                 │                 │                  │
        ┌────────▼───────┐ ┌──────▼──────┐ ┌────────▼────────┐
        │ QueryService   │ │IngestionSvc │ │ Memory Manager  │
        └────────┬───────┘ └──────┬──────┘ └─────────────────┘
                 │                │
        ┌────────▼───────┐ ┌─────▼────────────────────────┐
        │  RAG Chain      │ │ Loader → Splitter → Embedder │
        │  (LCEL)         │ └─────────────┬────────────────┘
        └────────┬───────┘               │
                 │                        │
    ┌────────────┼────────────┐          │
    │            │            │          │
┌───▼───┐ ┌─────▼─────┐ ┌───▼───┐     │
│Retriever│ │RAG Prompt │ │ChatLLM│     │
└───┬───┘ └───────────┘ └───────┘     │
    │                                   │
    └──────────────┬───────────────────┘
                   │
            ┌──────▼──────┐
            │   ChromaDB   │
            │ (Vector Store)│
            └─────────────┘
```

**Query path:** User question arrives via the API, is handed to `QueryService`, which invokes the LCEL-built RAG chain. The chain runs retrieval (embedding the question, searching ChromaDB) in parallel with a passthrough of the original question, feeds both into the prompt template, sends the prompt to ChatOpenAI, and parses the response.

**Ingestion path:** Documents are loaded from disk, split into chunks, embedded via OpenAI, and stored in ChromaDB for later retrieval.

---

## Prerequisites

- **Python 3.11+** -- required for modern type syntax (`str | None`) used throughout
- **OpenAI API key** -- get one at <https://platform.openai.com/api-keys>
- **pip** -- for installing Python packages (or any compatible package manager)
- **make** (optional) -- for running convenience commands via the Makefile
- **Docker** (optional) -- for containerized deployment

---

## Quick Start

**1. Clone the repository**

```bash
git clone <repository-url>
cd langchainPractice
```

**2. Create and activate a virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**3. Install dependencies**

```bash
make install
# or: pip install -r requirements.txt
```

**4. Configure environment variables**

```bash
cp .env.example .env
```

Open `.env` and set your OpenAI API key:

```
OPENAI_API_KEY=sk-your-actual-api-key
```

**5. Ingest the sample knowledge base**

```bash
make ingest
# or: python scripts/ingest.py
```

This loads the documents in `data/knowledge_base/`, splits them into chunks, computes embeddings, and writes the vector store to `data/vectorstore/`.

**6. Start the API server**

```bash
make run
# or: uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**7. Ask a question**

```bash
curl -s http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is LangChain?"}' | python -m json.tool
```

Or use the interactive CLI:

```bash
make cli
# or: python scripts/query_cli.py
```

The Swagger UI is available at <http://localhost:8000/docs>.

---

## Environment Variables

All configuration is loaded from environment variables (or a `.env` file). See `.env.example` for a fully annotated template.

| Variable | Description | Default |
|---|---|---|
| `OPENAI_API_KEY` | **Required.** Your OpenAI API key. | _(none)_ |
| `LLM_MODEL_NAME` | Chat model for answer generation. Options: `gpt-4o-mini`, `gpt-4o`, `gpt-4-turbo`, `gpt-3.5-turbo`. | `gpt-4o-mini` |
| `LLM_TEMPERATURE` | Sampling temperature (0.0 = deterministic, 2.0 = creative). | `0.2` |
| `EMBEDDING_MODEL_NAME` | Embedding model for vectorization. Options: `text-embedding-3-small`, `text-embedding-3-large`, `text-embedding-ada-002`. | `text-embedding-3-small` |
| `CHUNK_SIZE` | Maximum characters per document chunk. | `1000` |
| `CHUNK_OVERLAP` | Character overlap between consecutive chunks. | `200` |
| `RETRIEVAL_TOP_K` | Number of relevant chunks to retrieve per query. | `4` |
| `KNOWLEDGE_BASE_DIR` | Path to the directory containing source documents. | `data/knowledge_base` |
| `VECTOR_STORE_DIR` | Path to the ChromaDB persistence directory. | `data/vectorstore` |
| `APP_NAME` | Application name shown in health check responses. | `Knowledge Assistant` |
| `APP_HOST` | Host address for the server. | `0.0.0.0` |
| `APP_PORT` | Port for the server. | `8000` |
| `LOG_LEVEL` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). | `INFO` |
| `DEBUG` | Enable debug mode. | `false` |
| `ENABLE_MEMORY` | Enable conversation memory for multi-turn queries. | `true` |
| `MEMORY_MAX_MESSAGES` | Maximum message pairs to retain per session. | `10` |

---

## How Ingestion Works

Ingestion transforms raw documents into a searchable vector store. The pipeline has four stages:

```
 Documents on disk          Chunked text            Vectors              Persistent store
 ┌───────────────┐     ┌──────────────────┐    ┌──────────────┐    ┌─────────────────┐
 │ .md .txt .pdf │ ──► │ RecursiveChar-   │ ──►│ OpenAI       │ ──►│    ChromaDB      │
 │               │     │ TextSplitter     │    │ Embeddings   │    │  (vectorstore/)  │
 └───────────────┘     └──────────────────┘    └──────────────┘    └─────────────────┘
     1. Load              2. Split               3. Embed             4. Store
```

1. **Load** -- Document loaders (`TextLoader`, `UnstructuredMarkdownLoader`, `PyPDFLoader`) read files from `data/knowledge_base/` and produce LangChain `Document` objects, each carrying the file content and metadata (source file name, file type).

2. **Split** -- `RecursiveCharacterTextSplitter` breaks each document into overlapping chunks of `CHUNK_SIZE` characters with `CHUNK_OVERLAP` overlap. The recursive strategy tries splitting on paragraph breaks first, then sentences, then words, preserving semantic coherence.

3. **Embed** -- `OpenAIEmbeddings` sends each chunk to the OpenAI API and receives back a high-dimensional vector (1536 dimensions for `text-embedding-3-small`). These vectors capture the semantic meaning of the text.

4. **Store** -- Chunks and their vectors are written to a ChromaDB collection on disk at `data/vectorstore/`. ChromaDB handles indexing for fast similarity search at query time.

---

## How Querying Works

When a user submits a question, the RAG chain processes it through these steps:

```
 Question             Retrieval            Prompt Assembly        LLM              Response
 ┌──────────┐     ┌──────────────┐     ┌─────────────────┐   ┌──────────┐    ┌──────────┐
 │ "How does│ ──► │ Embed query, │ ──► │ Insert context + │──►│ ChatOpenAI│──► │ Parsed   │
 │  RAG     │     │ search top-k │     │ question into    │   │ (gpt-4o- │    │ answer + │
 │  work?"  │     │ in ChromaDB  │     │ prompt template  │   │  mini)   │    │ sources  │
 └──────────┘     └──────────────┘     └─────────────────┘   └──────────┘    └──────────┘
     1. Receive       2. Retrieve           3. Prompt             4. Generate     5. Parse
```

1. **Receive** -- The question arrives at `/api/query` with an optional `session_id` for conversation continuity.

2. **Retrieve** -- The question is embedded using the same model that was used during ingestion. ChromaDB performs a similarity search and returns the `RETRIEVAL_TOP_K` most relevant chunks. This runs inside a `RunnableParallel` alongside a `RunnablePassthrough` that forwards the original question.

3. **Prompt** -- Retrieved chunks are formatted into a context block and inserted into a `ChatPromptTemplate` along with the question, source citations, and any conversation history.

4. **Generate** -- The assembled prompt is sent to the ChatOpenAI model, which produces an answer grounded in the retrieved context.

5. **Parse** -- `StrOutputParser` extracts the text from the `AIMessage`. The response is returned alongside source document metadata for transparency.

If conversation memory is enabled, the question and answer are appended to the session history, allowing follow-up questions that reference prior exchanges.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check. Returns service status and whether the vector store is ready. |
| `POST` | `/api/query` | Submit a question. Returns an AI-generated answer with source citations. |
| `POST` | `/api/ingest` | Trigger document ingestion. Loads, splits, embeds, and stores all documents. |
| `POST` | `/api/memory/clear` | Clear conversation memory for a specific session. |

Interactive documentation is auto-generated at `/docs` (Swagger UI) and `/redoc` (ReDoc).

---

## Example Requests

### Health Check

```bash
curl -s http://localhost:8000/health | python -m json.tool
```

```json
{
    "status": "healthy",
    "app_name": "Knowledge Assistant",
    "version": "1.0.0",
    "vector_store_ready": true
}
```

### Query (single question)

```bash
curl -s http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is LangChain and what are its main components?"}' \
  | python -m json.tool
```

```json
{
    "answer": "LangChain is a framework for building applications powered by large language models. Its main components include prompt templates, chains, agents, memory, and document loaders...",
    "source_documents": [
        {
            "source_file": "langchain-overview.md",
            "content_preview": "LangChain is a framework designed to simplify the creation of applications..."
        }
    ],
    "num_sources": 4,
    "session_id": null
}
```

### Query (with conversation memory)

```bash
curl -s http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "session_id": "session-abc"}' \
  | python -m json.tool
```

Follow up in the same session:

```bash
curl -s http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How does it handle large documents?", "session_id": "session-abc"}' \
  | python -m json.tool
```

### Ingest Documents

```bash
curl -s -X POST http://localhost:8000/api/ingest | python -m json.tool
```

```json
{
    "status": "success",
    "documents_loaded": 5,
    "chunks_created": 42,
    "chunk_size": 1000,
    "chunk_overlap": 200,
    "embedding_model": "text-embedding-3-small",
    "vector_store_path": "data/vectorstore"
}
```

### Clear Session Memory

```bash
curl -s http://localhost:8000/api/memory/clear \
  -H "Content-Type: application/json" \
  -d '{"session_id": "session-abc"}' \
  | python -m json.tool
```

```json
{
    "status": "cleared",
    "session_id": "session-abc"
}
```

---

## Running Tests

The test suite uses `pytest` and covers configuration validation, document splitting, loading, prompt construction, output parsing, services, and API routes.

```bash
# Run all tests
make test

# Run tests with coverage report
make test-cov

# Run a specific test file
python -m pytest tests/test_config.py -v

# Run tests matching a keyword
python -m pytest tests/ -k "test_splitter" -v
```

---

## Code Quality

The project uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting.

```bash
# Check for linting issues
make lint

# Auto-format code and fix auto-fixable issues
make format

# Run both linting and tests
make check
```

Ruff configuration is defined in `pyproject.toml`.

---

## Project Structure

```
langchainPractice/
├── app/                          # Application source code
│   ├── __init__.py
│   ├── main.py                   # FastAPI application entry point and lifespan setup
│   ├── api/
│   │   ├── routes.py             # API route handlers (health, query, ingest, memory)
│   │   ├── dependencies.py       # FastAPI dependency injection for services
│   │   └── models.py             # Pydantic request/response schemas
│   ├── core/
│   │   ├── config.py             # Pydantic BaseSettings configuration, loads from .env
│   │   ├── logging.py            # Structured logging setup
│   │   └── errors.py             # Custom exception hierarchy for domain errors
│   ├── chains/
│   │   ├── rag_chain.py          # RAG chain built with LCEL (pipe operator, RunnableParallel)
│   │   ├── prompts.py            # ChatPromptTemplate definitions for RAG, condense, simple
│   │   └── output_parsers.py     # StrOutputParser and Pydantic-based structured output
│   ├── services/
│   │   ├── query_service.py      # Orchestrates RAG queries with optional conversation memory
│   │   └── ingestion_service.py  # Orchestrates the full document ingestion pipeline
│   ├── ingestion/
│   │   ├── loader.py             # Document loaders (TextLoader, MarkdownLoader, PyPDFLoader)
│   │   ├── splitter.py           # RecursiveCharacterTextSplitter configuration
│   │   └── embedder.py           # OpenAIEmbeddings + ChromaDB vector store management
│   └── utils/
│       └── helpers.py            # Timing decorator, text sanitization utilities
├── data/
│   └── knowledge_base/           # Sample documents for ingestion
│       ├── langchain-overview.md
│       ├── python-best-practices.md
│       ├── fastapi-guide.txt
│       ├── rag-patterns.md
│       └── deployment-guide.txt
├── tests/                        # pytest test suite
├── scripts/
│   ├── ingest.py                 # Standalone CLI script for document ingestion
│   └── query_cli.py              # Interactive terminal-based query interface
├── docs/                         # Supplementary documentation
│   ├── learning-guide.md         # Guided walkthrough of LangChain concepts in this project
│   ├── api-examples.md           # Extended API usage examples
│   └── operational-notes.md      # Deployment and operational considerations
├── .env.example                  # Annotated environment variable template
├── requirements.txt              # Pinned Python dependencies
├── pyproject.toml                # Project metadata, Ruff config, pytest config
├── Makefile                      # Convenience commands (install, run, test, lint, etc.)
├── Dockerfile                    # Container image definition
├── .gitignore                    # Git ignore rules
└── .dockerignore                 # Docker build context exclusions
```

---

## Docker Support

### Build the image

```bash
docker build -t knowledge-assistant .
```

### Run the container

```bash
docker run -p 8000:8000 --env-file .env knowledge-assistant
```

The server will be available at `http://localhost:8000`.

### Ingest documents inside the container

To run ingestion inside a running container:

```bash
docker exec -it <container-id> python scripts/ingest.py
```

### Persist the vector store across restarts

Mount a volume so the ChromaDB data survives container restarts:

```bash
docker run -p 8000:8000 \
  --env-file .env \
  -v $(pwd)/data/vectorstore:/app/data/vectorstore \
  knowledge-assistant
```

---

## Configuration Guide

All settings are controlled through environment variables. Here are common adjustments:

### Change the LLM model

Set `LLM_MODEL_NAME` in your `.env` file. For higher quality answers at higher cost:

```
LLM_MODEL_NAME=gpt-4o
```

For the fastest and cheapest option:

```
LLM_MODEL_NAME=gpt-4o-mini
```

### Adjust chunk size and overlap

Smaller chunks yield more precise retrieval but may lose context. Larger chunks preserve context but can dilute relevance.

```
CHUNK_SIZE=500       # Smaller, more precise chunks
CHUNK_OVERLAP=100    # Less overlap
```

After changing chunk settings, re-run ingestion:

```bash
make ingest
```

### Retrieve more or fewer documents

Increase `RETRIEVAL_TOP_K` to provide more context to the LLM (at the cost of more tokens):

```
RETRIEVAL_TOP_K=6
```

### Use a different embedding model

For higher quality embeddings (more expensive, 3072 dimensions):

```
EMBEDDING_MODEL_NAME=text-embedding-3-large
```

After changing the embedding model, you must re-ingest all documents since the vector dimensions will differ.

### Adjust conversation memory

Disable memory for stateless single-turn queries:

```
ENABLE_MEMORY=false
```

Or increase the history window:

```
MEMORY_MAX_MESSAGES=20
```

---

## Extending the Project

This project is designed as a foundation. Here are ideas for extending it:

### Add new document types

Add loaders for new file formats in `app/ingestion/loader.py`. LangChain provides loaders for CSV, JSON, HTML, DOCX, and many more. Register new file extensions in the loader dispatch logic.

### Swap LLM providers

Replace `ChatOpenAI` with `ChatAnthropic`, `ChatGoogleGenerativeAI`, or any other LangChain-compatible chat model. The LCEL chain does not depend on the specific provider -- only the model initialization needs to change.

### Add web document loaders

Use `WebBaseLoader` or `RecursiveUrlLoader` from `langchain-community` to ingest content directly from URLs, allowing the assistant to answer questions about web pages.

### Implement re-ranking

Add a re-ranking step after retrieval to improve answer quality. Use Cohere's `CohereRerank` or a cross-encoder model to reorder retrieved chunks by relevance before sending them to the LLM.

### Add authentication

Protect the API endpoints with API key validation, OAuth2, or JWT tokens using FastAPI's built-in security utilities. This is necessary before any production deployment.

### Add streaming responses

Replace `.invoke()` with `.stream()` on the LCEL chain and use FastAPI's `StreamingResponse` to send tokens to the client as they are generated, reducing perceived latency.

### Switch vector stores

Replace ChromaDB with Pinecone, Weaviate, Qdrant, or pgvector by swapping the vector store initialization in `app/ingestion/embedder.py`. The retriever interface remains the same.

---

## Troubleshooting

### `OPENAI_API_KEY is required` error at startup

The application validates that `OPENAI_API_KEY` is set when it loads configuration. Ensure your `.env` file exists in the project root, contains a valid key, and does not have extra whitespace or quotes around the value:

```
# Correct
OPENAI_API_KEY=sk-abc123...

# Wrong -- do not wrap in quotes
OPENAI_API_KEY="sk-abc123..."
```

### `VectorStoreNotFoundError` when querying

The vector store has not been created yet. Run ingestion first:

```bash
make ingest
```

Verify the store exists:

```bash
ls data/vectorstore/
```

### OpenAI rate limit errors (429)

You are exceeding your OpenAI API rate limits. Solutions:

- Wait a moment and retry.
- Reduce `RETRIEVAL_TOP_K` to send fewer tokens per request.
- Switch to a cheaper model (`gpt-4o-mini`) for development.
- Check your OpenAI usage dashboard at <https://platform.openai.com/usage>.

### `ModuleNotFoundError` or import errors

Ensure you have activated your virtual environment and installed all dependencies:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

If you see errors related to `unstructured` or `pypdf`, these are optional dependencies for specific document loaders. Install them explicitly if needed:

```bash
pip install unstructured pypdf
```

### ChromaDB version conflicts

ChromaDB occasionally introduces breaking changes. If you encounter `chromadb` errors after updating, try deleting the vector store and re-ingesting:

```bash
make clean
make ingest
```

### Tests fail with configuration errors

Tests may fail if your `.env` file contains invalid values that get loaded during test collection. The test suite should mock configuration, but if issues persist, ensure your `.env` file has valid (not placeholder) values, or temporarily rename it while running tests.

---

## Learning Resources

- [LangChain Documentation](https://python.langchain.com/docs/introduction/) -- official docs covering all modules and integrations
- [LangChain Expression Language (LCEL)](https://python.langchain.com/docs/concepts/lcel/) -- guide to the pipe-based composition system used throughout this project
- [RAG Concepts](https://python.langchain.com/docs/concepts/rag/) -- LangChain's explanation of Retrieval-Augmented Generation
- [LangChain How-To Guides](https://python.langchain.com/docs/how_to/) -- task-oriented guides for common LangChain operations
- [ChromaDB Documentation](https://docs.trychroma.com/) -- the vector store used in this project
- [FastAPI Documentation](https://fastapi.tiangolo.com/) -- the web framework powering the API layer
- [Pydantic Documentation](https://docs.pydantic.dev/) -- data validation and settings management
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference) -- underlying API for chat and embedding models

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
