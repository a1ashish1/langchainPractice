# Operational Notes

Practical guidance for running, debugging, and maintaining the Knowledge Assistant.

---

## Common Failures and Solutions

### 1. "OPENAI_API_KEY is required"

**Symptom:** Application fails to start or returns configuration errors.

**Cause:** The `.env` file is missing or doesn't contain `OPENAI_API_KEY`.

**Fix:**
```bash
cp .env.example .env
# Edit .env and add your real API key
```

Verify:
```bash
grep OPENAI_API_KEY .env
# Should show: OPENAI_API_KEY=sk-... (your actual key)
```

### 2. "Vector store not found. Run ingestion first."

**Symptom:** Queries return HTTP 503.

**Cause:** The vector store hasn't been built yet (`data/vectorstore/` doesn't exist).

**Fix:**
```bash
make ingest
```

This loads documents from `data/knowledge_base/`, chunks them, embeds them, and
stores vectors in ChromaDB.

### 3. "No documents found in knowledge base"

**Symptom:** Ingestion fails with a 400 error.

**Cause:** The `data/knowledge_base/` directory is empty or contains no supported file types.

**Fix:** Add `.md`, `.txt`, or `.pdf` files to `data/knowledge_base/`.

Verify:
```bash
ls data/knowledge_base/
# Should show: langchain-overview.md, python-best-practices.md, etc.
```

### 4. OpenAI Rate Limit Errors

**Symptom:** Queries fail intermittently with HTTP 502.

**Cause:** Too many API calls in a short period, or you're on a free tier.

**Fix:**
- Wait 30-60 seconds and retry
- Check your OpenAI usage dashboard: https://platform.openai.com/usage
- Upgrade your OpenAI plan for higher rate limits
- Reduce `RETRIEVAL_TOP_K` to lower the context size (fewer tokens per request)

### 5. Import Errors After Installation

**Symptom:** `ModuleNotFoundError: No module named 'langchain_chroma'`

**Cause:** Dependencies not fully installed.

**Fix:**
```bash
pip install -r requirements.txt
# Or if using a virtual environment:
python3 -m pip install -r requirements.txt
```

Check that all LangChain packages are installed:
```bash
pip list | grep langchain
```

Expected output:
```
langchain           0.3.x
langchain-chroma    0.2.x
langchain-community 0.3.x
langchain-core      0.3.x
langchain-openai    0.2.x
langchain-text-splitters 0.3.x
```

### 6. ChromaDB Corruption

**Symptom:** Queries fail with ChromaDB internal errors.

**Cause:** Vector store files are corrupted (interrupted ingestion, disk issues).

**Fix:**
```bash
make clean    # Removes data/vectorstore/
make ingest   # Rebuilds from scratch
```

---

## Debugging Tips

### Enable Debug Logging

Set `LOG_LEVEL=DEBUG` in your `.env` file to see detailed logs:

```
DEBUG logs show:
- Every document loaded and its metadata
- Chunk counts per document
- Retriever search results
- Prompt content sent to the LLM
- Full error tracebacks
```

### Inspect the Vector Store

Check how many chunks are stored:

```python
# Quick check script
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vs = Chroma(
    persist_directory="data/vectorstore",
    embedding_function=embeddings,
    collection_name="knowledge_base",
)
print(f"Chunks in vector store: {vs._collection.count()}")
```

### Test Retrieval Quality

To check what the retriever finds for a query:

```python
docs = vs.similarity_search("What is LangChain?", k=4)
for i, doc in enumerate(docs):
    print(f"\n--- Chunk {i+1} (Source: {doc.metadata.get('source_file')}) ---")
    print(doc.page_content[:200])
```

If retrieval quality is poor:
- Try different `CHUNK_SIZE` values (smaller = more precise)
- Increase `CHUNK_OVERLAP` to avoid losing context at boundaries
- Check if your query phrasing matches the document language
- Add more relevant documents to the knowledge base

### Inspect API Requests

Use the Swagger UI at `http://localhost:8000/docs` to test endpoints
interactively. It shows request/response schemas and lets you try
requests directly.

---

## Local Development Notes

### Virtual Environment

Always use a virtual environment to avoid dependency conflicts:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Auto-Reload

The `make run` command uses `--reload`, which automatically restarts the
server when you modify Python files. This is for development only.

### Running Specific Tests

```bash
# Run a single test file
pytest tests/test_config.py -v

# Run a specific test class
pytest tests/test_api.py::TestQueryEndpoint -v

# Run a specific test
pytest tests/test_splitter.py::TestSplitDocuments::test_preserves_metadata -v

# Run tests matching a pattern
pytest -k "test_query" -v
```

### Checking Token Usage

OpenAI charges per token. To estimate costs:
- Each query uses ~500-2000 tokens (depends on context size and answer length)
- `gpt-4o-mini` costs ~$0.15 per million input tokens
- Embedding calls are cheap (~$0.02 per million tokens)
- Ingestion is a one-time cost per document set

Monitor usage at: https://platform.openai.com/usage

---

## Production Caveats

### What This Project Implements

- Structured logging (JSON mode available)
- Configuration via environment variables
- Input validation on all endpoints
- Custom error handling with meaningful HTTP status codes
- Modular architecture with clear boundaries
- Docker support
- Unit tests with mocks

### What Production Would Additionally Need

| Concern | Current State | Production Need |
|---------|--------------|-----------------|
| Authentication | None | JWT, API keys, or OAuth |
| Rate limiting | None | Per-user/IP limits |
| Conversation memory | In-memory | Redis or database |
| Vector store | Local ChromaDB | Managed service (Pinecone, etc.) |
| Monitoring | Basic logging | Prometheus + Grafana + alerting |
| LLM tracing | None | LangSmith or LangFuse |
| Streaming | None | SSE for real-time responses |
| Caching | None | Redis for frequent queries |
| CI/CD | None | GitHub Actions + automated tests |
| Load balancing | Single process | Nginx + multiple workers |
| CORS | Allow all | Restrict to known origins |
| HTTPS | None | TLS termination at load balancer |

### Scaling Considerations

**Current capacity:** Single process, handles ~5-10 concurrent users.

**To scale:**
1. Add `--workers N` to Uvicorn (or use Gunicorn)
2. Move ChromaDB to a managed vector database
3. Move conversation memory to Redis
4. Add response caching for repeated queries
5. Use async embedding calls for faster ingestion
6. Add a job queue for background ingestion

### Data Freshness

The vector store is a snapshot of your documents at ingestion time.
If documents change:
1. Re-run `make ingest` to rebuild
2. No incremental updates — full rebuild each time
3. For production, automate this with a scheduled job or file watcher

---

## Recovery Procedures

### Full Reset

If everything seems broken:

```bash
make clean          # Remove vector store and caches
make install        # Reinstall dependencies
make ingest         # Rebuild vector store
make test           # Verify everything works
make run            # Start the server
```

### Just Rebuild the Vector Store

```bash
make clean          # or: rm -rf data/vectorstore/
make ingest
```

### Verify the Installation

```bash
python3 -c "import langchain; print(langchain.__version__)"
python3 -c "import chromadb; print(chromadb.__version__)"
python3 -c "import fastapi; print(fastapi.__version__)"
```

---

## Cost Estimation

For the sample knowledge base (5 documents, ~42 chunks):

| Operation | Tokens Used | Estimated Cost |
|-----------|------------|----------------|
| Initial ingestion (embedding) | ~20,000 | ~$0.001 |
| Single query (embedding + LLM) | ~1,000-3,000 | ~$0.001 |
| 100 queries per day | ~200,000 | ~$0.03/day |

Costs increase linearly with knowledge base size and query volume.
Using `gpt-4o-mini` is significantly cheaper than `gpt-4o`.
