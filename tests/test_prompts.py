"""Tests for prompt template construction."""

from langchain_core.messages import HumanMessage, SystemMessage

from app.chains.prompts import CONDENSE_QUESTION_PROMPT, RAG_PROMPT, SIMPLE_QA_PROMPT


class TestRAGPrompt:
    """Test the RAG prompt template."""

    def test_contains_required_variables(self):
        """RAG prompt should expect context, sources, and question."""
        input_vars = RAG_PROMPT.input_variables
        assert "context" in input_vars
        assert "sources" in input_vars
        assert "question" in input_vars

    def test_formats_with_context(self):
        """RAG prompt should format correctly with all variables."""
        messages = RAG_PROMPT.format_messages(
            context="LangChain is a framework for LLM apps.",
            sources="langchain.md",
            question="What is LangChain?",
            chat_history=[],
        )

        assert len(messages) >= 2
        system_msg = messages[0]
        human_msg = messages[-1]
        assert "LangChain is a framework" in system_msg.content
        assert "langchain.md" in system_msg.content
        assert "What is LangChain?" in human_msg.content

    def test_system_prompt_instructs_grounding(self):
        """System prompt should instruct the LLM to ground answers in context."""
        messages = RAG_PROMPT.format_messages(
            context="test context",
            sources="test.md",
            question="test question",
            chat_history=[],
        )
        system_content = messages[0].content.lower()
        assert "context" in system_content
        assert "don't have enough information" in system_content or "don't know" in system_content


class TestCondenseQuestionPrompt:
    """Test the conversation question condenser."""

    def test_contains_required_variables(self):
        """Should expect chat_history_text and question."""
        messages = CONDENSE_QUESTION_PROMPT.format_messages(
            chat_history_text="User: What is RAG?\nAssistant: RAG is...",
            question="Tell me more about it",
        )
        assert len(messages) >= 2

    def test_formats_with_history(self):
        """Should include chat history and question in the formatted prompt."""
        messages = CONDENSE_QUESTION_PROMPT.format_messages(
            chat_history_text="User: What is LangChain?\nAssistant: LangChain is...",
            question="How does it work?",
        )
        full_text = " ".join(m.content for m in messages)
        assert "LangChain" in full_text
        assert "How does it work?" in full_text


class TestSimpleQAPrompt:
    """Test the simple QA prompt."""

    def test_formats_with_question(self):
        messages = SIMPLE_QA_PROMPT.format_messages(question="What is Python?")
        assert len(messages) == 2
        assert "What is Python?" in messages[-1].content
