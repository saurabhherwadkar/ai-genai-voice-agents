"""OpenAI Whisper STT provider for speech transcription."""

import openai

from voice_agents.config.settings import get_settings
from voice_agents.models.schemas import TranscriptionResult
from voice_agents.utils.logger import get_logger

logger = get_logger(__name__)


class WhisperSTT:
    """
    OpenAI Whisper speech-to-text provider.

    Uses the Whisper API for high-quality batch transcription.
    """

    def __init__(self) -> None:
        """Initialize Whisper STT client."""
        self._settings = get_settings()
        self._client = openai.AsyncOpenAI(api_key=self._settings.openai_api_key)

    async def transcribe(self, audio_data: bytes, filename: str = "audio.wav") -> TranscriptionResult:
        """
        Transcribe audio using OpenAI Whisper.

        Args:
            audio_data: Raw audio file bytes.
            filename: Filename hint for the API.

        Returns:
            TranscriptionResult with transcribed text.
        """
        # Create an in-memory file-like object for the API
        transcript = await self._client.audio.transcriptions.create(
            model="whisper-1",
            file=(filename, audio_data),
            language=self._settings.stt.language,
            response_format="verbose_json",
        )

        text = transcript.text if hasattr(transcript, "text") else str(transcript)
        duration = transcript.duration if hasattr(transcript, "duration") else 0.0

        logger.debug("whisper_transcription_complete", text=text[:50])
        return TranscriptionResult(
            text=text,
            confidence=0.95,  # Whisper doesn't return confidence scores
            is_final=True,
            language=self._settings.stt.language,
            duration_ms=duration * 1000,
        )
