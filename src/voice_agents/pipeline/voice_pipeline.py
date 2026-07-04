"""
Voice pipeline orchestrating the STT → LLM → TTS flow.

Manages the full lifecycle of a voice interaction: capture audio,
transcribe to text, generate LLM response, synthesize to speech.
"""

from datetime import datetime, timezone

from voice_agents.config.settings import get_settings
from voice_agents.llm.client import ConversationLLM
from voice_agents.models.schemas import ConversationTurn, TranscriptionResult
from voice_agents.stt.deepgram_provider import DeepgramSTT
from voice_agents.stt.whisper_provider import WhisperSTT
from voice_agents.tts.elevenlabs_provider import ElevenLabsTTS
from voice_agents.tts.openai_provider import OpenAITTS
from voice_agents.utils.logger import get_logger

logger = get_logger(__name__)


class VoicePipeline:
    """
    Orchestrates the complete STT → LLM → TTS voice pipeline.

    Coordinates speech recognition, language model processing, and speech
    synthesis for real-time voice conversations.
    """

    def __init__(self) -> None:
        """Initialize pipeline with configured providers."""
        self._settings = get_settings()
        # Initialize STT provider
        if self._settings.stt.provider == "deepgram":
            self._stt = DeepgramSTT()
        else:
            self._stt = WhisperSTT()
        # Initialize TTS provider
        if self._settings.tts.provider == "elevenlabs":
            self._tts = ElevenLabsTTS()
        else:
            self._tts = OpenAITTS()
        # Initialize LLM
        self._llm = ConversationLLM()
        # Conversation history
        self._history: list[ConversationTurn] = []

    async def process_audio(self, audio_data: bytes) -> dict:
        """
        Process audio input through the full pipeline.

        Args:
            audio_data: Raw audio bytes from the user.

        Returns:
            Dictionary with 'text' (response), 'audio' (speech bytes), and metadata.
        """
        logger.info("pipeline_processing_audio", audio_size=len(audio_data))

        # Step 1: Speech-to-Text
        transcription = await self._stt.transcribe(audio_data)
        if not transcription.text.strip():
            return {"text": "", "audio": b"", "transcription": "", "skipped": True}

        logger.info("stt_complete", text=transcription.text[:50])

        # Record user turn
        user_turn = ConversationTurn(
            role="user",
            text=transcription.text,
            timestamp=datetime.now(timezone.utc),
        )
        self._history.append(user_turn)

        # Step 2: LLM Response Generation
        response_text = await self._llm.generate_response(transcription.text, self._history)
        logger.info("llm_complete", response_length=len(response_text))

        # Record assistant turn
        assistant_turn = ConversationTurn(
            role="assistant",
            text=response_text,
            timestamp=datetime.now(timezone.utc),
        )
        self._history.append(assistant_turn)

        # Step 3: Text-to-Speech
        audio_response = await self._tts.synthesize(response_text)
        logger.info("tts_complete", audio_size=len(audio_response))

        return {
            "text": response_text,
            "audio": audio_response,
            "transcription": transcription.text,
            "skipped": False,
        }

    async def process_text(self, text: str) -> dict:
        """
        Process text input (bypass STT) through LLM → TTS.

        Args:
            text: User's text input.

        Returns:
            Dictionary with response text and audio.
        """
        # Record user turn
        self._history.append(ConversationTurn(role="user", text=text, timestamp=datetime.now(timezone.utc)))

        # Generate response
        response_text = await self._llm.generate_response(text, self._history)
        self._history.append(ConversationTurn(role="assistant", text=response_text, timestamp=datetime.now(timezone.utc)))

        # Synthesize speech
        audio = await self._tts.synthesize(response_text)

        return {"text": response_text, "audio": audio, "transcription": text, "skipped": False}

    def get_history(self) -> list[ConversationTurn]:
        """Return conversation history."""
        return self._history

    def reset(self) -> None:
        """Reset conversation history."""
        self._history = []
        logger.info("pipeline_reset")
