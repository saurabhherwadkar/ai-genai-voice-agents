"""Tests for conversation management."""

import time

import pytest

from voice_agents.conversation.manager import ConversationManager
from voice_agents.models.schemas import ConversationState


@pytest.fixture
def manager() -> ConversationManager:
    return ConversationManager()


class TestConversationManager:
    def test_initial_state_is_idle(self, manager: ConversationManager) -> None:
        assert manager.state == ConversationState.IDLE

    def test_start_listening(self, manager: ConversationManager) -> None:
        manager.start_listening()
        assert manager.state == ConversationState.LISTENING

    def test_state_transitions(self, manager: ConversationManager) -> None:
        manager.start_listening()
        manager.start_processing()
        assert manager.state == ConversationState.PROCESSING
        manager.start_speaking()
        assert manager.state == ConversationState.SPEAKING
        manager.finish_speaking()
        assert manager.state == ConversationState.LISTENING
        assert manager.turn_count == 1

    def test_interrupt_while_speaking(self, manager: ConversationManager) -> None:
        manager.start_listening()
        manager.start_processing()
        manager.start_speaking()
        result = manager.interrupt()
        assert result is True
        assert manager.state == ConversationState.INTERRUPTED

    def test_interrupt_while_not_speaking(self, manager: ConversationManager) -> None:
        manager.start_listening()
        result = manager.interrupt()
        assert result is False

    def test_max_turns_detection(self, manager: ConversationManager) -> None:
        # Simulate reaching max turns
        for _ in range(50):
            manager.start_listening()
            manager.start_processing()
            manager.start_speaking()
            manager.finish_speaking()
        assert manager.is_max_turns_reached() is True

    def test_reset(self, manager: ConversationManager) -> None:
        manager.start_listening()
        manager.start_processing()
        manager.reset()
        assert manager.state == ConversationState.IDLE
        assert manager.turn_count == 0
