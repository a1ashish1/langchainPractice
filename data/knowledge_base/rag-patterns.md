# RAG Patterns and Best Practices

## What is RAG?

Retrieval-Augmented Generation (RAG) is a technique that enhances the capabilities of Large Language Models (LLMs) by providing them with relevant external knowledge at query time. Instead of relying solely on the model's training data (which may be outdated or incomplete), RAG retrieves relevant documents and includes them in the prompt.

## Why RAG?

LLMs have several limitations that RAG addresses:

1. **Knowledge Cutoff**: LLMs are trained on data up to a certain date. RAG provides access to current information.
2. **Hallucination**: LLMs can generate plausible but incorrect information. RAG grounds answers in actual documents.
3. **Domain Specificity**: General-purpose LLMs may not know about your specific domain. RAG injects domain knowledge.
4. **Traceability**: With RAG, you can cite the specific documents that informed the answer.
5. **Privacy**: Your private documents stay in your vector store, not in the LLM's training data.

## The RAG Pipeline

### Ingestion Phase (Offline)

```
Documents → Load → Split → Embed → Store in Vector DB
```

1. **Document Loading**: Read documents from various sources (files, databases, APIs)
2. **Text Splitting**: Break documents into chunks suitable for embedding
3. **Embedding Generation**: Convert each chunk into a numerical vector
4. **Vector Storage**: Store vectors with metadata in a vector database

### Query Phase (Online)

```
Question → Embed → Search Vector DB → Retrieve Chunks → Augment Prompt → Generate Answer
```

1. **Question Embedding**: Convert the user's question into a vector
2. **Similarity Search**: Find the most similar document chunks
3. **Context Assembly**: Format retrieved chunks into a prompt context
4. **Answer Generation**: Send the augmented prompt to the LLM
5. **Response Formatting**: Return the answer with source citations

## Chunking Strategies

### Fixed-Size Chunking
Split text into chunks of a fixed character or token count. Simple but may break mid-sentence.

### Recursive Character Splitting
The recommended approach. Tries to split on natural boundaries:
1. Paragraph breaks (\n\n)
2. Line breaks (\n)
3. Sentences (. )
4. Words ( )

### Semantic Chunking
Groups semantically related sentences together. More complex but produces more coherent chunks.

### Document-Aware Splitting
Respects document structure (headers, sections, code blocks). Best for structured documents like Markdown.

## Chunk Size Guidelines

| Use Case | Chunk Size | Overlap | Notes |
|----------|-----------|---------|-------|
| Precise Q&A | 500-800 | 100 | Smaller chunks = more precise retrieval |
| Summarization | 1000-2000 | 200 | Larger chunks = more context per chunk |
| Code | 1500-2000 | 200 | Don't break functions mid-way |
| General | 1000 | 200 | Good default for most cases |

## Retrieval Strategies

### Similarity Search
The most basic approach. Returns the k most similar chunks based on vector distance.

### Maximum Marginal Relevance (MMR)
Balances relevance with diversity. Avoids returning multiple chunks that say the same thing.

### Hybrid Search
Combines semantic search (embeddings) with keyword search (BM25). Catches both semantic matches and exact keyword matches.

### Filtered Search
Uses metadata filters to narrow the search space. For example, only search documents from a specific category or date range.

## Prompt Engineering for RAG

### Key Principles

1. **Instruct grounding**: Tell the LLM to only use provided context
2. **Handle uncertainty**: Tell it to say "I don't know" when context is insufficient
3. **Request citations**: Ask for source references in the answer
4. **Set tone**: Define the expected response style
5. **Limit scope**: Prevent the LLM from going off-topic

### Example System Prompt

```
You are a knowledge assistant. Answer questions ONLY based on the provided context.
If the context doesn't contain the answer, say "I don't have this information."
Always cite the source document name when referencing specific information.
```

## Common Failure Modes

1. **Irrelevant Retrieval**: Query doesn't match relevant chunks
   - Fix: Improve chunking, try different embedding models, use hybrid search

2. **Missing Context**: Relevant info split across chunks
   - Fix: Increase chunk overlap, use larger chunks, try semantic chunking

3. **Hallucination Despite Context**: LLM ignores context and makes things up
   - Fix: Strengthen the system prompt, lower temperature, use a more capable model

4. **Too Much Context**: Retrieved chunks exceed the model's context window
   - Fix: Reduce top-k, use smaller chunks, implement re-ranking

5. **Outdated Information**: Vector store contains stale data
   - Fix: Implement re-ingestion pipelines, add timestamps, use metadata filtering

## Production Considerations

### Monitoring
- Track retrieval relevance (did the right docs come back?)
- Monitor LLM response quality
- Log latency per stage (embedding, retrieval, generation)
- Track token usage and costs

### Scaling
- Use a managed vector database (Pinecone, Weaviate) for large collections
- Implement caching for frequent queries
- Use async processing for concurrent requests
- Consider re-ranking retrieved results before sending to LLM

### Security
- Sanitize user inputs before embedding
- Implement access control on document retrieval
- Don't expose internal document paths in responses
- Rate limit API endpoints
