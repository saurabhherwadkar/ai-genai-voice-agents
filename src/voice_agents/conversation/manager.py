"""
Conversation manager handling turn-taking, interrupts, and silence detection.
"""

import time

from voice_agents.config.settings import get_settings
from voice_agents.models.schemas import ConversationState
from voice_agents.utils.logger import get_logger

logger = get_logger(__name__)


class ConversationManager:
    """
    Manages voice conversation state, turn-taking, and interrupt detection.

    Tracks the conversation state machine (idle → listening → processing →
    speaking) and handles user interruptions during assistant speech.
    """

    def __init__(self) -> None:
        """Initialize conversation manager."""
        self._settings = get_settings()
        self._state = ConversationState.IDLE
        self._last_audio_time: float = 0.0
        self._turn_count: int = 0
        self._is_speaking: bool = False

    @property
    def state(self) -> ConversationState:
        """Get current conversation state."""
        return self._state

    @property
    def turn_count(self) -> int:
        """Get the number of completed turns."""
        return self._turn_count

    def start_listening(self) -> None:
        """Transition to listening state."""
        self._state = ConversationState.LISTENING
        self._last_audio_time = time.time()
        logger.debug("state_changed", state="listening")

    def audio_received(self) -> None:
        """Record that audio was received (resets silence timer)."""
        self._last_audio_time = time.time()

    def is_silence_detected(self) -> bool:
        """
        Check if silence threshold has been exceeded.

        Returns:
            True if user has been silent longer than the configured threshold.
        """
        if self._state != ConversationState.LISTENING:
            return False
        elapsed_ms = (time.time() - self._last_audio_time) * 1000
        return elapsed_ms >= self._settings.conversation.silence_threshold_ms

    def start_processing(self) -> None:
        """Transition to processing state (LLM generating response)."""
        self._state = ConversationState.PROCESSING
        logger.debug("state_changed", state="processing")

    def start_speaking(self) -> None:
        """Transition to speaking state (TTS playing)."""
        self._state = ConversationState.SPEAKING
        self._is_speaking = True
        logger.debug("state_changed", state="speaking")

    def finish_speaking(self) -> None:
        """Complete speaking and return to listening."""
        self._state = ConversationState.LISTENING
        self._is_speaking = False
        self._turn_count += 1
        self._last_audio_time = time.time()
        logger.debug("state_changed", state="listening", turn=self._turn_count)

    def interrupt(self) -> bool:
        """
        Handle user interrupt during assistant speech.

        Returns:
            True if interrupt was accepted (we were speaking).
        """
        if not self._settings.conversation.interrupt_enabled:
            return False
        if self._state == ConversationState.SPEAKING:
            self._state = ConversationState.INTERRUPTED
            self._is_speaking = False
            logger.info("conversation_interrupted", turn=self._turn_count)
            return True
        return False

    def is_max_turns_reached(self) -> bool:
        """Check if maximum conversation turns have been reached."""
        return self._turn_count >= self._settings.conversation.max_turns

    def reset(self) -> None:
        """Reset conversation state."""
        self._state = ConversationState.IDLE
        self._turn_count = 0
        self._is_speaking = False
