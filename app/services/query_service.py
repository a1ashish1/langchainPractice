"""
Query Service — Orchestrates the RAG Query Pipeline.

=== LANGCHAIN LEARNING NOTE ===
The query pipeline is the "read" side of RAG. It handles user questions:

  User Question
    → Embed the question (same embedding model as ingestion!)
    → Search vector store for similar chunks (semantic search)
    → Format retrieved chunks into context
    → Send context + question to LLM
    → Parse and return the answer with sources

This service manages:
  - Vector store loading
  - Retriever configuration
  - Chain construction
  - Optional conversation memory
  - Error handling and graceful degradation

Conversation Memory:
  LLMs are stateless — each call is independent. To support follow-up
  questions like "Tell me more about that", we need to maintain conversation
  history and pass it with each request. LangChain provides memory abstractions
  for this. Here we use a simple in-memory chat history.
=== END LEARNING NOTE ===
"""

import logging
from typing import Any

from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI

from app.chains.rag_chain import create_rag_chain_with_sources
from app.core.config import Settings, get_settings
from app.core.errors import LLMProviderError, QueryError, VectorStoreNotFoundError
from app.ingestion.embedder import create_embeddings, load_vector_store

logger = logging.getLogger(__name__)


class ConversationMemory:
    """
    Simple conversation memory that stores recent messages.

    === LEARNING NOTE ===
    This is a simplified version of LangChain's memory abstractions.
    In production, you might use:
      - ConversationBufferWindowMemory (keeps last N messages)
      - ConversationSummaryMemory (LLM summarizes old messages)
      - Redis-backed memory (persists across restarts)

    We implement it manually here for clarity and to show what memory
    actually does under the hood: it's just a list of messages passed
    back into the prompt on each turn.
    === END LEARNING NOTE ===
    """

    def __init__(self, max_messages: int = 10) -> None:
        self.max_messages = max_messages
        self._messages: List[Dict[str, str]] = []

    def add_exchange(self, question: str, answer: str) -> None:
        """Record a question-answer pair."""
        self._messages.append({"role": "human", "content": question})
        self._messages.append({"role": "assistant", "content": answer})
        # Trim to max size (pairs of messages)
        max_total = self.max_messages * 2
        if len(self._messages) > max_total:
            self._messages = self._messages[-max_total:]

    def get_langchain_messages(self) -> list:
        """Convert to LangChain message objects for prompt injection."""
        messages = []
        for msg in self._messages:
            if msg["role"] == "human":
                messages.append(HumanMessage(content=msg["content"]))
            else:
                messages.append(AIMessage(content=msg["content"]))
        return messages

    def get_history_text(self) -> str:
        """Get conversation history as formatted text."""
        if not self._messages:
            return "No previous conversation."
        lines = []
        for msg in self._messages:
            role = "User" if msg["role"] == "human" else "Assistant"
            lines.append(f"{role}: {msg['content']}")
        return "\n".join(lines)

    def clear(self) -> None:
        """Clear all stored messages."""
        self._messages.clear()

    @property
    def is_empty(self) -> bool:
        return len(self._messages) == 0


class QueryService:
    """
    Orchestrates the RAG query pipeline.

    This is the main service called by the API layer. It:
      1. Loads the vector store (built during ingestion)
      2. Creates a retriever from the vector store
      3. Builds the RAG chain
      4. Executes the chain with the user's question
      5. Returns the answer with source citations
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._vector_store = None
        self._rag_chain = None
        self._llm = None
        # Conversation memories keyed by session ID
        self._memories: Dict[str, ConversationMemory] = {}

    def _get_or_create_memory(self, session_id: str) -> ConversationMemory:
        """Get or create conversation memory for a session."""
        if session_id not in self._memories:
            self._memories[session_id] = ConversationMemory(
                max_messages=self.settings.memory_max_messages
            )
        return self._memories[session_id]

    def _ensure_initialized(self) -> None:
        """
        Lazy-initialize the LLM, vector store, and RAG chain.

        We use lazy initialization so the service can be created at app
        startup without requiring the vector store to exist yet. The store
        is only needed when the first query arrives.
        """
        if self._rag_chain is not None:
            return

        logger.info("Initializing query service components")

        # Create LLM
        self._llm = ChatOpenAI(
            model=self.settings.llm_model_name,
            temperature=self.settings.llm_temperature,
        )

        # Load vector store
        embeddings = create_embeddings(model_name=self.settings.embedding_model_name)

        try:
            self._vector_store = load_vector_store(
                embeddings=embeddings,
                persist_directory=self.settings.vector_store_path,
            )
        except FileNotFoundError:
            raise VectorStoreNotFoundError()

        # Create retriever from vector store
        # as_retriever() converts a vector store into a LangChain Retriever,
        # which has a standard .invoke(query) interface for use in chains.
        retriever = self._vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.settings.retrieval_top_k},
        )

        # Build the RAG chain
        self._rag_chain = create_rag_chain_with_sources(
            llm=self._llm,
            retriever=retriever,
        )

        logger.info("Query service initialized successfully")

    def query(
        self,
        question: str,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Process a user question through the RAG pipeline.

        Args:
            question: The user's question.
            session_id: Optional session ID for conversation memory.

        Returns:
            Dict with 'answer', 'source_documents', and 'num_sources'.

        Raises:
            VectorStoreNotFoundError: If ingestion hasn't been run.
            QueryError: If the query fails.
            LLMProviderError: If the LLM call fails.
        """
        if not question or not question.strip():
            raise QueryError(
                message="Question cannot be empty",
                detail="Provide a non-empty question string.",
            )

        logger.info("Processing query: %s", question[:100])

        self._ensure_initialized()

        try:
            result = self._rag_chain(question)

            # Store in conversation memory if session tracking is enabled
            if session_id and self.settings.enable_memory:
                memory = self._get_or_create_memory(session_id)
                memory.add_exchange(question, result["answer"])

            result["session_id"] = session_id
            return result

        except VectorStoreNotFoundError:
            raise
        except Exception as e:
            error_str = str(e).lower()
            if "api key" in error_str or "authentication" in error_str:
                raise LLMProviderError(
                    message="LLM provider authentication failed",
                    detail="Check your OPENAI_API_KEY in the .env file.",
                ) from e
            if "rate limit" in error_str:
                raise LLMProviderError(
                    message="LLM provider rate limit reached",
                    detail="Wait a moment and try again.",
                ) from e
            raise QueryError(
                message="Query processing failed",
                detail=str(e),
            ) from e

    def clear_memory(self, session_id: str) -> None:
        """Clear conversation memory for a session."""
        if session_id in self._memories:
            self._memories[session_id].clear()
            logger.info("Cleared memory for session %s", session_id)

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store collection."""
        self._ensure_initialized()
        try:
            collection = self._vector_store._collection
            return {
                "total_documents": collection.count(),
                "collection_name": "knowledge_base",
                "vector_store_path": str(self.settings.vector_store_path),
            }
        except Exception as e:
            logger.warning("Could not get collection stats: %s", e)
            return {"error": str(e)}
