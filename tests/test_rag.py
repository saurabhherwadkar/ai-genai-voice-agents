"""Tests for voice-enabled RAG."""

from unittest.mock import AsyncMock, patch

import pytest

from voice_agents.rag.voice_rag import VoiceRAG


@pytest.fixture
def rag() -> VoiceRAG:
    return VoiceRAG()


class TestVoiceRAG:
    def test_add_document(self, rag: VoiceRAG) -> None:
        rag.add_document("Test Doc", "This is about Python programming.")
        assert rag.get_document_count() == 1

    def test_retrieve_matching_document(self, rag: VoiceRAG) -> None:
        rag.add_document("Python Guide", "Python is a programming language used for AI and web development.")
        rag.add_document("Cooking", "Pasta is made from flour and water.")
        result = rag._retrieve("What is Python used for?")
        assert "Python" in result
        assert "Pasta" not in result

    def test_retrieve_no_match(self, rag: VoiceRAG) -> None:
        rag.add_document("Cooking", "Pasta is made from flour and water.")
        result = rag._retrieve("quantum physics")
        # No overlap so empty result
        assert result == ""

    def test_multiple_documents(self, rag: VoiceRAG) -> None:
        rag.add_document("Doc 1", "Machine learning is a subset of AI.")
        rag.add_document("Doc 2", "Deep learning uses neural networks for AI tasks.")
        rag.add_document("Doc 3", "Cooking recipes for beginners.")
        result = rag._retrieve("What is machine learning in AI?")
        assert "AI" in result
