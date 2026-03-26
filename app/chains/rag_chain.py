"""
RAG Chain Construction Module.

=== LANGCHAIN LEARNING NOTE ===
This is where everything comes together. The RAG chain is the heart of our
application, built using LangChain Expression Language (LCEL).

LCEL is LangChain's modern way to compose components using the | (pipe)
operator, similar to Unix pipes. Each component in the chain:
  1. Receives input from the previous component
  2. Processes it
  3. Passes output to the next component

Our RAG chain flow:
  User Question
    → Retriever (finds relevant document chunks)
    → Prompt Template (formats question + context into a prompt)
    → Chat Model (generates an answer)
    → Output Parser (extracts the text)
    → Structured Response (with sources and metadata)

Key LCEL concepts used here:
  - RunnablePassthrough: Passes input through unchanged (for the question)
  - RunnableParallel: Runs multiple operations in parallel (retrieval + passthrough)
  - | (pipe): Chains components sequentially
  - .invoke(): Executes the chain with input
=== END LEARNING NOTE ===
"""

import logging
from typing import Any, Dict

from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_openai import ChatOpenAI

from app.chains.prompts import RAG_PROMPT

logger = logging.getLogger(__name__)


def format_documents(docs: list) -> str:
    """
    Format retrieved documents into a single context string for the prompt.

    Each document chunk is separated by a divider and labeled with its
    source file for traceability. This formatted string becomes the
    {context} variable in our prompt template.
    """
    if not docs:
        return "No relevant documents found."

    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source_file", "Unknown")
        formatted.append(f"[Document {i} — Source: {source}]\n{doc.page_content}")

    return "\n\n---\n\n".join(formatted)


def extract_source_names(docs: list) -> str:
    """Extract unique source file names from retrieved documents."""
    sources = list(dict.fromkeys(doc.metadata.get("source_file", "Unknown") for doc in docs))
    return ", ".join(sources)


def create_rag_chain(
    llm: ChatOpenAI,
    retriever: Any,
) -> Any:
    """
    Build the complete RAG chain using LCEL.

    Architecture of the chain:

        ┌─────────────┐
        │ User Query   │
        └──────┬───────┘
               │
        ┌──────▼───────┐
        │ RunnableParallel │  ← Runs retrieval + passthrough simultaneously
        │  ├─ retriever → format_documents → context
        │  ├─ retriever → extract_sources → sources
        │  └─ passthrough → question
        └──────┬───────┘
               │
        ┌──────▼───────┐
        │ RAG Prompt    │  ← Fills in {context}, {sources}, {question}
        └──────┬───────┘
               │
        ┌──────▼───────┐
        │ Chat Model    │  ← Generates the answer
        └──────┬───────┘
               │
        ┌──────▼───────┐
        │ StrOutputParser│ ← Extracts text from AIMessage
        └──────┬───────┘
               │
        ┌──────▼───────┐
        │ Final Answer  │
        └──────────────┘

    Args:
        llm: The chat model (e.g., ChatOpenAI with gpt-4o-mini).
        retriever: A LangChain retriever (from vector store).

    Returns:
        A runnable LCEL chain.
    """

    # RunnableParallel runs the retriever and passthrough in parallel.
    # The retriever fetches relevant docs; passthrough keeps the original question.
    retrieval_chain = RunnableParallel(
        context=retriever | format_documents,
        sources=retriever | extract_source_names,
        question=RunnablePassthrough(),
    )

    # The full RAG chain: retrieve → prompt → LLM → parse
    rag_chain = retrieval_chain | RAG_PROMPT | llm | StrOutputParser()

    logger.info("RAG chain created successfully")
    return rag_chain


def create_rag_chain_with_sources(
    llm: ChatOpenAI,
    retriever: Any,
) -> Any:
    """
    Build a RAG chain that returns both the answer AND retrieved source documents.

    This variant is useful when you need to show citations in the UI.
    It uses RunnableParallel to run the answer chain and source retrieval
    side by side, returning both.

    Returns a dict with keys: 'answer', 'source_documents'
    """

    def run_chain(question: str) -> Dict[str, Any]:
        # Step 1: Retrieve relevant documents
        docs = retriever.invoke(question)

        # Step 2: Format context for the prompt
        context = format_documents(docs)
        sources = extract_source_names(docs)

        # Step 3: Build and invoke the answer chain
        answer_chain = RAG_PROMPT | llm | StrOutputParser()
        answer = answer_chain.invoke(
            {
                "context": context,
                "sources": sources,
                "question": question,
                "chat_history": [],
            }
        )

        # Step 4: Return answer with source metadata
        source_metadata = [
            {
                "source_file": doc.metadata.get("source_file", "Unknown"),
                "content_preview": doc.page_content[:200] + "..."
                if len(doc.page_content) > 200
                else doc.page_content,
            }
            for doc in docs
        ]

        return {
            "answer": answer,
            "source_documents": source_metadata,
            "num_sources": len(docs),
        }

    return run_chain
