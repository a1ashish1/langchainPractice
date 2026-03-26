# LangChain: A Comprehensive Overview

## What is LangChain?

LangChain is an open-source framework designed to simplify the development of applications powered by large language models (LLMs). It provides a standard interface for chains, integrations with other tools, and end-to-end chains for common applications.

LangChain was created by Harrison Chase and first released in October 2022. It has since become one of the most popular frameworks for building LLM-powered applications, with a thriving ecosystem of tools and integrations.

## Core Concepts

### 1. Models

LangChain supports two types of language models:

- **LLMs**: Models that take a string as input and return a string (e.g., GPT-3 text-davinci-003)
- **Chat Models**: Models that take a list of messages as input and return a message (e.g., GPT-4, Claude)

Chat models are the modern standard. They use a message-based interface with roles like "system", "human", and "assistant".

### 2. Prompt Templates

Prompt templates help you construct prompts dynamically. Instead of hardcoding prompts, you define templates with variables:

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant specialized in {topic}"),
    ("human", "{question}")
])
```

### 3. Chains

Chains are sequences of operations that process input step by step. In modern LangChain, chains are built using LCEL (LangChain Expression Language) with the pipe operator:

```python
chain = prompt | llm | output_parser
result = chain.invoke({"topic": "Python", "question": "What is a decorator?"})
```

### 4. Output Parsers

Output parsers transform the raw text from an LLM into structured data:

- **StrOutputParser**: Returns the raw string
- **JsonOutputParser**: Parses JSON from the response
- **PydanticOutputParser**: Validates against a Pydantic model

### 5. Retrieval-Augmented Generation (RAG)

RAG is a technique that enhances LLM responses by providing relevant context from external documents. The process:

1. **Document Loading**: Read files (PDF, Markdown, HTML, etc.)
2. **Text Splitting**: Break documents into manageable chunks
3. **Embedding**: Convert chunks into numerical vectors
4. **Vector Storage**: Store vectors in a searchable database
5. **Retrieval**: Find relevant chunks based on query similarity
6. **Generation**: Use retrieved chunks as context for the LLM

### 6. Embeddings

Embeddings convert text into dense numerical vectors that capture semantic meaning. Similar texts produce similar vectors, enabling semantic search.

OpenAI's text-embedding-3-small is a popular choice: efficient, affordable, and effective for most use cases.

### 7. Vector Stores

Vector stores are databases optimized for similarity search:

- **ChromaDB**: Local, lightweight, great for development
- **FAISS**: Facebook's library, very fast for large datasets
- **Pinecone**: Managed cloud service, scales easily
- **Weaviate**: Open-source, feature-rich
- **pgvector**: PostgreSQL extension, use your existing DB

### 8. Document Loaders

LangChain provides 100+ document loaders for different sources:

- TextLoader for .txt files
- PyPDFLoader for PDF files
- UnstructuredMarkdownLoader for .md files
- WebBaseLoader for web pages
- CSVLoader for CSV files

### 9. Text Splitters

Text splitters break documents into chunks for embedding:

- **RecursiveCharacterTextSplitter**: The recommended default. Tries to split on paragraph boundaries, then sentences, then words.
- **TokenTextSplitter**: Splits based on token count (useful for staying within model limits)
- **MarkdownTextSplitter**: Respects markdown structure

Key parameters:
- `chunk_size`: Maximum chunk size (characters or tokens)
- `chunk_overlap`: Overlap between chunks to preserve context

## LangChain Expression Language (LCEL)

LCEL is the modern way to compose LangChain components. It uses the `|` operator to chain components:

```python
chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```

Benefits of LCEL:
- Streaming support out of the box
- Async support
- Parallel execution where possible
- Easy composition and reuse

## Architecture Patterns

### Simple Chain
```
Input → Prompt → LLM → Output Parser → Result
```

### RAG Chain
```
Question → Retriever → Context + Question → Prompt → LLM → Answer
```

### Agent
```
Input → LLM (decides which tool to use) → Tool → LLM (interprets result) → Output
```

## Best Practices

1. **Use chat models** over completion models — they're more capable and flexible
2. **Use LCEL** for chain composition — it's the modern standard
3. **Tune chunk sizes** for your use case — there's no universal optimal size
4. **Use the same embedding model** for ingestion and querying
5. **Add metadata** to documents for filtering and source tracking
6. **Handle errors gracefully** — LLM calls can fail, timeout, or return unexpected output
7. **Monitor costs** — every LLM and embedding call costs money
8. **Cache when possible** — LLM calls are expensive and slow

## Common Pitfalls

- Chunks too large: embeddings become vague averages
- Chunks too small: lose context, more API calls
- Missing overlap: information at chunk boundaries gets lost
- Wrong model: using GPT-4 when GPT-4o-mini would suffice
- No error handling: LLM APIs are unreliable
- Hardcoded prompts: use templates for flexibility
