# API Examples

Complete curl examples and expected responses for every endpoint.

After starting the server (`make run`), the API is available at `http://localhost:8000`.
Interactive docs are at `http://localhost:8000/docs` (Swagger UI).

---

## Health Check

Check if the service is running and the vector store is available.

### Request

```bash
curl http://localhost:8000/health
```

### Response (200 OK)

```json
{
  "status": "healthy",
  "app_name": "Knowledge Assistant",
  "version": "1.0.0",
  "vector_store_ready": true
}
```

### Response when vector store not built

```json
{
  "status": "healthy",
  "app_name": "Knowledge Assistant",
  "version": "1.0.0",
  "vector_store_ready": false
}
```

Note: The service is "healthy" even without a vector store — it just can't answer
queries yet. Check `vector_store_ready` to know if ingestion has been run.

---

## Ask a Question

Submit a question to the knowledge assistant.

### Basic Query

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is LangChain?"}'
```

### Response (200 OK)

```json
{
  "answer": "LangChain is an open-source framework designed to simplify the development of applications powered by large language models (LLMs). It provides a standard interface for chains, integrations with other tools, and end-to-end chains for common applications. LangChain was created by Harrison Chase and first released in October 2022.\n\nKey features include:\n- Standard interface for working with LLMs and chat models\n- Prompt template management\n- Chain composition using LCEL (LangChain Expression Language)\n- Retrieval-Augmented Generation (RAG) support\n- 100+ document loaders and integrations",
  "source_documents": [
    {
      "source_file": "langchain-overview.md",
      "content_preview": "LangChain is an open-source framework designed to simplify the development of applications powered by large language models (LLMs). It provides a standard interface for chains, integrations with..."
    },
    {
      "source_file": "rag-patterns.md",
      "content_preview": "Retrieval-Augmented Generation (RAG) is a technique that enhances the capabilities of Large Language Models (LLMs) by providing them with relevant external knowledge at query time..."
    }
  ],
  "num_sources": 4,
  "session_id": null
}
```

### Query with Conversation Memory

Send a `session_id` to maintain conversation context across requests:

```bash
# First question
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "session_id": "my-session-1"}'

# Follow-up question (same session)
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are common failure modes?", "session_id": "my-session-1"}'
```

The second query benefits from knowing the first question was about RAG.

### Query about Python

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are Python best practices for error handling?"}'
```

### Query about FastAPI

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I structure a FastAPI application?"}'
```

### Query about Deployment

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How should I deploy a Python application to production?"}'
```

### Error: Vector Store Not Ready (503)

If you query before running ingestion:

```json
{
  "detail": {
    "error": "Vector store not found. Run ingestion first.",
    "detail": "Execute 'make ingest' or 'python scripts/ingest.py' to build the vector index."
  }
}
```

### Error: Empty Question (422)

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": ""}'
```

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": ["body", "question"],
      "msg": "String should have at least 1 character",
      "input": ""
    }
  ]
}
```

---

## Trigger Ingestion

Rebuild the vector store from documents in `data/knowledge_base/`.

### Request

```bash
curl -X POST http://localhost:8000/api/ingest
```

### Response (200 OK)

```json
{
  "status": "success",
  "documents_loaded": 5,
  "chunks_created": 42,
  "chunk_size": 1000,
  "chunk_overlap": 200,
  "embedding_model": "text-embedding-3-small",
  "vector_store_path": "/path/to/project/data/vectorstore"
}
```

### Error: Empty Knowledge Base (400)

If `data/knowledge_base/` is empty:

```json
{
  "detail": {
    "error": "No documents found in knowledge base: /path/to/data/knowledge_base",
    "detail": "Add .md, .txt, or .pdf files to the knowledge_base directory."
  }
}
```

---

## Clear Conversation Memory

Reset the conversation history for a specific session.

### Request

```bash
curl -X POST http://localhost:8000/api/memory/clear \
  -H "Content-Type: application/json" \
  -d '{"session_id": "my-session-1"}'
```

### Response (200 OK)

```json
{
  "status": "cleared",
  "session_id": "my-session-1"
}
```

---

## OpenAPI Documentation

FastAPI automatically generates interactive API docs:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **OpenAPI JSON**: http://localhost:8000/openapi.json

These are generated from the Pydantic models and route decorators in the code.
No manual documentation needed.

---

## Using HTTPie (Alternative to curl)

If you prefer HTTPie:

```bash
# Health check
http GET localhost:8000/health

# Query
http POST localhost:8000/api/query question="What is LangChain?"

# Query with session
http POST localhost:8000/api/query question="What is RAG?" session_id="s1"

# Ingest
http POST localhost:8000/api/ingest

# Clear memory
http POST localhost:8000/api/memory/clear session_id="s1"
```

---

## Using Python requests

```python
import requests

BASE_URL = "http://localhost:8000"

# Health check
resp = requests.get(f"{BASE_URL}/health")
print(resp.json())

# Ask a question
resp = requests.post(
    f"{BASE_URL}/api/query",
    json={"question": "What is LangChain?", "session_id": "python-session"}
)
data = resp.json()
print(f"Answer: {data['answer']}")
print(f"Sources: {[s['source_file'] for s in data['source_documents']]}")

# Trigger ingestion
resp = requests.post(f"{BASE_URL}/api/ingest")
print(resp.json())
```
