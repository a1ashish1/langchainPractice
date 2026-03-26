"""
Output Parsers Module.

=== LANGCHAIN LEARNING NOTE ===
Output Parsers transform raw LLM text output into structured data.

Why this matters:
  LLMs return free-form text. In a real application, you often need
  structured data — JSON objects, lists, typed fields. Output parsers:

  1. Provide format instructions to the LLM (telling it what structure to use)
  2. Parse the LLM's response into a Python object
  3. Handle parsing failures gracefully

LangChain offers several parsers:
  - StrOutputParser: Simplest — just returns the string (used in basic chains)
  - PydanticOutputParser: Parses into a Pydantic model (typed, validated)
  - JsonOutputParser: Parses raw JSON
  - CommaSeparatedListOutputParser: Parses comma-separated lists

We use StrOutputParser for the main RAG chain (we want natural text answers)
and PydanticOutputParser to demonstrate structured output for the learning
value.
=== END LEARNING NOTE ===
"""

from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field


# StrOutputParser: The simplest parser — extracts the string content from
# an AIMessage. Used in the main RAG chain because we want natural language.
str_output_parser = StrOutputParser()


class StructuredAnswer(BaseModel):
    """
    Structured response format for demonstrating PydanticOutputParser.

    In production, you might use this for:
      - API responses that downstream services consume
      - Extracting specific fields from LLM output
      - Enforcing response schema contracts
    """

    answer: str = Field(description="The answer to the user's question")
    confidence: str = Field(
        description="Confidence level: 'high', 'medium', or 'low'",
    )
    sources: list[str] = Field(
        default_factory=list,
        description="List of source document names used",
    )
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="Suggested follow-up questions the user might ask",
    )


class DocumentSummary(BaseModel):
    """Structured format for document summaries."""

    title: str = Field(description="Brief title for the summary")
    key_points: list[str] = Field(description="Main points from the document")
    topics: list[str] = Field(description="Topics covered in the document")
