# LangChain Learning Guide

A beginner-friendly walkthrough of the LangChain concepts demonstrated in this project.
Read this after you've followed the Quick Start in the README.

---

## Table of Contents

1. [What is LangChain?](#what-is-langchain)
2. [The RAG Pattern](#the-rag-pattern)
3. [Project Flow Overview](#project-flow-overview)
4. [Key Modules Explained](#key-modules-explained)
5. [How a Query Travels Through the System](#how-a-query-travels-through-the-system)
6. [How Ingestion Works](#how-ingestion-works)
7. [How to Modify Prompts](#how-to-modify-prompts)
8. [How to Swap Vector Stores](#how-to-swap-vector-stores)
9. [How to Swap LLM Providers](#how-to-swap-llm-providers)
10. [Key LangChain Concepts Reference](#key-langchain-concepts-reference)

---

## What is LangChain?

LangChain is a Python (and JavaScript) framework that provides building blocks for
applications powered by Large Language Models (LLMs). Think of it as a toolkit that
standardizes how you:

- Send prompts to LLMs
- Parse their responses
- Connect LLMs to external data (documents, databases, APIs)
- Chain multiple operations together
- Build agents that can use tools

Without LangChain, you'd write custom code for each of these tasks. LangChain gives
you reusable, composable components with a consistent interface.

### Why Use LangChain Instead of Calling OpenAI Directly?

You *can* call the OpenAI API directly. But as your application grows, you'll need:

| Concern | Raw API | With LangChain |
|---------|---------|----------------|
| Prompt management | String concatenation | Typed templates with variables |
| Output parsing | Manual JSON parsing | Built-in parsers with validation |
| Retrieval | Build your own | Retriever abstraction over any vector DB |
| Chaining steps | Manual orchestration | LCEL pipe operator (`\|`) |
| Swapping providers | Rewrite API calls | Change one import |
| Memory | Build from scratch | Memory abstractions |
| Observability | Manual logging | LangSmith integration |

LangChain provides the abstractions so you focus on your application logic, not
plumbing.

---

## The RAG Pattern

RAG (Retrieval-Augmented Generation) is the core pattern used in this project.
It solves a fundamental LLM limitation: **LLMs only know what they were trained on.**

Your company's internal docs, your latest product specs, your personal notes —
the LLM has never seen them. RAG bridges this gap:

```
Your Documents -> [Embed] -> Vector Database (offline, once)

User Question -> [Embed] -> Search Vector DB -> Relevant Chunks
                                                      |
                                                      v
                         LLM <- [Prompt: Question + Relevant Chunks]
                                                      |
                                                      v
                                              Grounded Answer
```

**Step 1 (Offline — Ingestion):**
Load your documents, split them into chunks, convert each chunk into a numerical
vector (embedding), and store these vectors in a database.

**Step 2 (Online — Query):**
When a user asks a question, convert it to a vector, find similar vectors in the
database, retrieve the associated text chunks, and include them in the LLM prompt
as context. The LLM generates an answer grounded in your specific documents.

---

## Project Flow Overview

There are two main flows in this application:

### Ingestion Flow (Write Path)

```
data/knowledge_base/*.md,*.txt
        |
        v
  Document Loaders (loader.py)
  - TextLoader, UnstructuredMarkdownLoader, PyPDFLoader
        |
        v
  Text Splitter (splitter.py)
  - RecursiveCharacterTextSplitter(chunk_size=1000, overlap=200)
        |
        v
  Embedding Model (embedder.py)
  - OpenAIEmbeddings("text-embedding-3-small")
        |
        v
  Vector Store (embedder.py)
  - ChromaDB at data/vectorstore/
```

### Query Flow (Read Path)

```
  User Question: "What is LangChain?"
        |
        v
  QueryService (query_service.py)
        |
        v
  Retriever (from ChromaDB)
  - Embeds the question
  - Finds top-k similar chunks
        |
        v
  RAG Chain (rag_chain.py)
  - Formats context + question into prompt
  - Calls ChatOpenAI
  - Parses response
        |
        v
  Response: { answer: "...", sources: [...] }
```

---

## Key Modules Explained

### `app/core/config.py` — Configuration

This is the first file that runs. It uses Pydantic's `BaseSettings` to load
all settings from environment variables and the `.env` file. Every tunable
parameter (model name, chunk size, API key) is defined here with types,
defaults, and validation.

**LangChain connection:** LangChain components need configuration (which model,
what temperature, embedding dimensions). This module centralizes all of that.

### `app/ingestion/loader.py` — Document Loaders

LangChain Document Loaders convert files into `Document` objects:

```python
Document(
    page_content="The actual text content...",
    metadata={"source_file": "langchain.md", "file_type": ".md"}
)
```

The `metadata` dictionary is crucial — it travels with the text through splitting,
embedding, and retrieval. When you get an answer, the metadata tells you which
source file the information came from.

**Key learning:** LangChain has 100+ loaders. We use three here, but the pattern
is the same for all of them: `loader = SomeLoader(path)` then `docs = loader.load()`.

### `app/ingestion/splitter.py` — Text Splitting

Why not just embed whole documents? Because:
1. Embedding models have input limits
2. Large texts produce vague, averaged embeddings
3. Retrieval is more precise with focused chunks

`RecursiveCharacterTextSplitter` is the recommended default. It tries to split
on natural boundaries:
1. First: paragraph breaks (`\n\n`)
2. Then: line breaks (`\n`)
3. Then: sentence ends (`. `)
4. Finally: spaces and characters

**Key learning:** Chunk size is one of the most impactful tuning parameters
in RAG. Too large = vague retrieval. Too small = missing context. Start with
1000 characters and 200 overlap, then adjust based on your use case.

### `app/ingestion/embedder.py` — Embeddings and Vector Store

This module does two things:

1. **Creates embeddings:** `OpenAIEmbeddings` converts text to 1536-dimensional
   vectors using OpenAI's API. Similar texts produce similar vectors.

2. **Manages the vector store:** ChromaDB stores these vectors on disk and
   supports fast similarity search. `Chroma.from_documents()` builds the index;
   `Chroma(persist_directory=...)` loads it later.

**Key learning:** You MUST use the same embedding model for ingestion and queries.
Vectors from different models are incompatible (different dimensions, different
vector spaces).

### `app/chains/prompts.py` — Prompt Templates

Instead of hardcoding prompts as strings, LangChain uses `ChatPromptTemplate`
to define templates with variables:

```python
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are an assistant. Context: {context}"),
    ("human", "{question}")
])
```

At runtime, variables are filled in:
```python
messages = RAG_PROMPT.format_messages(
    context="LangChain is a framework...",
    question="What is LangChain?"
)
```

**Key learning:** The system prompt is critical for RAG quality. It must instruct
the LLM to use ONLY the provided context, cite sources, and admit when it doesn't
have enough information.

### `app/chains/rag_chain.py` — The RAG Chain (LCEL)

This is where LangChain Expression Language (LCEL) shines. The chain is built
by piping components together:

```python
retrieval_chain = RunnableParallel(
    context=retriever | format_documents,    # Retrieve + format
    sources=retriever | extract_source_names, # Retrieve + extract names
    question=RunnablePassthrough(),            # Pass question through
)

rag_chain = retrieval_chain | RAG_PROMPT | llm | StrOutputParser()
```

**How to read this:**
1. `RunnableParallel` runs its three branches simultaneously
2. `retriever | format_documents` = retrieve docs, then format them
3. `RunnablePassthrough()` = pass the input through unchanged
4. The parallel results become a dict: `{context, sources, question}`
5. That dict fills the prompt template variables
6. The prompt goes to the LLM
7. The LLM response is parsed to a string

**Key learning:** LCEL is LangChain's core composition mechanism. Once you
understand `|` (pipe) and `RunnableParallel`, you can build any chain.

### `app/services/query_service.py` — Query Orchestration

The service layer sits between the API and the chains. It:
- Manages the lifecycle of the LLM, vector store, and chain (lazy init)
- Handles conversation memory (storing/retrieving chat history)
- Translates LangChain exceptions into application-level errors
- Validates inputs

**Key learning:** In production, you never expose LangChain internals directly
to API handlers. The service layer provides a clean boundary.

### `app/services/ingestion_service.py` — Ingestion Orchestration

Coordinates the full ingestion pipeline: load → split → embed → store.
Reports statistics about the ingestion (documents loaded, chunks created).

### `app/api/routes.py` — HTTP Endpoints

Thin route handlers that delegate to services. Each route:
1. Validates the request (via Pydantic models)
2. Calls the appropriate service
3. Handles errors and maps them to HTTP status codes
4. Returns a structured response

---

## How a Query Travels Through the System

Let's trace a real query step by step:

**You send:**
```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is LCEL?"}'
```

1. **FastAPI** receives the POST request and validates the JSON body
   against `QueryRequest`. If `question` is empty, you get a 422 error.

2. **Route handler** (`routes.py:query()`) gets a `QueryService` instance
   via dependency injection and calls `service.query("What is LCEL?")`.

3. **QueryService** checks if it's initialized. On first call, it:
   - Creates a `ChatOpenAI` instance with the configured model
   - Loads the `ChromaDB` vector store from disk
   - Creates a `retriever` from the vector store (with `search_kwargs={"k": 4}`)
   - Builds the RAG chain function

4. **Retriever** embeds "What is LCEL?" into a 1536-dim vector and
   searches ChromaDB for the 4 most similar chunk vectors.

5. **format_documents()** takes the 4 retrieved chunks and formats them:
   ```
   [Document 1 — Source: langchain-overview.md]
   LCEL is LangChain's modern way to compose components...

   ---

   [Document 2 — Source: rag-patterns.md]
   LangChain Expression Language uses the | operator...
   ```

6. **RAG_PROMPT** fills in the template:
   - System: "You are a knowledge assistant... Context: [formatted docs]"
   - Human: "What is LCEL?"

7. **ChatOpenAI** sends this to the OpenAI API and receives an answer.

8. **StrOutputParser** extracts the text from the AI message.

9. **Response** is assembled with the answer, source document metadata,
   and source count.

10. **FastAPI** serializes the `QueryResponse` to JSON and returns HTTP 200.

---

## How Ingestion Works

When you run `make ingest`:

1. **Script** (`scripts/ingest.py`) loads settings and creates an `IngestionService`.

2. **Clear** existing vector store (if `clear_existing=True`).

3. **Load**: Walk `data/knowledge_base/`, find all `.md`, `.txt`, `.pdf` files.
   Each file is loaded with the appropriate LangChain loader.

4. **Split**: All documents are split using `RecursiveCharacterTextSplitter`.
   With `chunk_size=1000` and `chunk_overlap=200`, a 5000-character document
   becomes roughly 6 chunks.

5. **Embed**: Each chunk is sent to OpenAI's embedding API, which returns
   a 1536-dimensional vector for each chunk.

6. **Store**: Vectors + metadata are stored in ChromaDB at `data/vectorstore/`.
   This directory persists across restarts.

7. **Report**: Statistics printed (documents loaded, chunks created, etc.).

---

## How to Modify Prompts

Prompts are in `app/chains/prompts.py`. The most important one is `RAG_SYSTEM_TEMPLATE`.

### Changing the tone

Edit the system template to change how the assistant responds:
```python
RAG_SYSTEM_TEMPLATE = """\
You are a friendly, casual assistant that explains things simply...
"""
```

### Adding constraints

Add rules to the system prompt:
```python
RAG_SYSTEM_TEMPLATE = """\
...
6. Always respond in bullet point format.
7. Keep answers under 200 words.
8. If asked about pricing, say "Contact sales."
...
"""
```

### Adding a new prompt

Create a new template in `prompts.py` and use it in a new chain:
```python
SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Summarize the following document concisely: {document}"),
    ("human", "Create a summary."),
])
```

---

## How to Swap Vector Stores

The vector store is isolated in `app/ingestion/embedder.py`. To swap ChromaDB
for FAISS:

1. Install: `pip install faiss-cpu`

2. Update `embedder.py`:
```python
from langchain_community.vectorstores import FAISS

def build_vector_store(chunks, embeddings, persist_directory):
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(persist_directory))
    return vector_store

def load_vector_store(embeddings, persist_directory):
    return FAISS.load_local(
        str(persist_directory),
        embeddings,
        allow_dangerous_deserialization=True,
    )
```

The rest of the application doesn't change because it interacts with the
vector store through the standard LangChain `retriever` interface
(`.as_retriever()`).

---

## How to Swap LLM Providers

The LLM is created in `app/services/query_service.py`. To use Anthropic
instead of OpenAI:

1. Install: `pip install langchain-anthropic`

2. Update the import and initialization:
```python
from langchain_anthropic import ChatAnthropic

self._llm = ChatAnthropic(
    model="claude-3-5-sonnet-20241022",
    temperature=self.settings.llm_temperature,
)
```

3. Set `ANTHROPIC_API_KEY` in your `.env` file.

Because LangChain's `ChatOpenAI` and `ChatAnthropic` both implement the
same `BaseChatModel` interface, the rest of the chain works unchanged.

---

## Key LangChain Concepts Reference

### ChatPromptTemplate
Defines a chat prompt with system/human/AI messages and template variables.
File: `app/chains/prompts.py`

### RunnablePassthrough
Passes its input through to the output unchanged. Used to forward the
question alongside retrieved context in a `RunnableParallel`.
File: `app/chains/rag_chain.py`

### RunnableParallel
Runs multiple operations simultaneously and returns a dict of results.
File: `app/chains/rag_chain.py`

### StrOutputParser
Extracts the string content from an LLM's `AIMessage` response.
File: `app/chains/output_parsers.py`, `app/chains/rag_chain.py`

### Retriever
An interface for fetching relevant documents. Created from a vector store
via `.as_retriever()`. Has a standard `.invoke(query)` method.
File: `app/services/query_service.py`

### OpenAIEmbeddings
Converts text to numerical vectors using OpenAI's embedding API.
File: `app/ingestion/embedder.py`

### Chroma (Vector Store)
Stores and searches embedding vectors locally using ChromaDB.
File: `app/ingestion/embedder.py`

### Document Loaders
Convert raw files into LangChain `Document` objects.
File: `app/ingestion/loader.py`

### RecursiveCharacterTextSplitter
Splits text into chunks, preferring natural boundaries.
File: `app/ingestion/splitter.py`

### LCEL (LangChain Expression Language)
The `|` pipe operator for composing LangChain components into chains.
File: `app/chains/rag_chain.py`

---

## Next Steps

After understanding this project, try:

1. **Add a new document type** — Add a CSV loader to `loader.py`
2. **Experiment with chunk sizes** — Change `CHUNK_SIZE` in `.env` and compare retrieval quality
3. **Modify the prompt** — Add new instructions to the system prompt
4. **Add an endpoint** — Create a `/api/sources` endpoint that lists all ingested documents
5. **Enable streaming** — Use `chain.stream()` instead of `chain.invoke()` for real-time responses
6. **Add LangSmith tracing** — Set `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` to trace chains
