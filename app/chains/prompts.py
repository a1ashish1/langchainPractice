"""
Prompt Templates Module.

=== LANGCHAIN LEARNING NOTE ===
Prompt Templates are one of LangChain's foundational abstractions.
Instead of manually concatenating strings to build prompts, templates:

  1. Separate prompt structure from variable content
  2. Validate that required variables are provided
  3. Enable reuse and versioning of prompts
  4. Integrate cleanly with LangChain's chain composition (LCEL)

ChatPromptTemplate works with chat models (like GPT-4) using the
message-based format:
  - SystemMessage: Sets the AI's role and behavior
  - HumanMessage: The user's input
  - AIMessage: Previous AI responses (for conversation context)

Why a system prompt matters for RAG:
  The system prompt tells the LLM to ground its answers in the provided
  context, cite sources, and say "I don't know" when the context doesn't
  contain the answer. Without this, the LLM might hallucinate answers
  that sound plausible but aren't supported by your documents.
=== END LEARNING NOTE ===
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ---------------------------------------------------------------------------
# RAG PROMPT — Used when answering questions with retrieved context
# ---------------------------------------------------------------------------

RAG_SYSTEM_TEMPLATE = """\
You are a knowledgeable assistant that answers questions based on the \
provided context documents. Follow these rules strictly:

1. ONLY use information from the provided context to answer questions.
2. If the context does not contain enough information, say: \
"I don't have enough information in the knowledge base to answer this question."
3. When citing information, reference the source document name.
4. Be concise but thorough. Use bullet points for multi-part answers.
5. If the question is ambiguous, ask for clarification.
6. Never make up information that isn't in the context.

Context from knowledge base:
---
{context}
---

Source documents: {sources}"""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_TEMPLATE),
        MessagesPlaceholder(variable_name="chat_history", optional=True),
        ("human", "{question}"),
    ]
)

# ---------------------------------------------------------------------------
# CONVERSATIONAL RAG PROMPT — Includes chat history for multi-turn context
# ---------------------------------------------------------------------------

CONDENSE_QUESTION_TEMPLATE = """\
Given the following conversation history and a new question, rephrase the \
new question to be a standalone question that captures the full context. \
If the new question is already standalone, return it unchanged.

Chat History:
{chat_history_text}

New Question: {question}

Standalone Question:"""

CONDENSE_QUESTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "You rephrase follow-up questions into standalone questions."),
        ("human", CONDENSE_QUESTION_TEMPLATE),
    ]
)

# ---------------------------------------------------------------------------
# SIMPLE QA PROMPT — For direct questions without RAG (used in examples)
# ---------------------------------------------------------------------------

SIMPLE_QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Answer the user's question clearly and concisely.",
        ),
        ("human", "{question}"),
    ]
)
