"""OpenAI TTS provider for speech synthesis."""

import openai

from voice_agents.config.settings import get_settings
from voice_agents.utils.logger import get_logger

logger = get_logger(__name__)


class OpenAITTS:
    """OpenAI text-to-speech provider using the TTS API."""

    def __init__(self) -> None:
        """Initialize OpenAI TTS client."""
        self._settings = get_settings()
        self._client = openai.AsyncOpenAI(api_key=self._settings.openai_api_key)

    async def synthesize(self, text: str, voice: str = "alloy") -> bytes:
        """
        Synthesize text to speech.

        Args:
            text: Text to convert.
            voice: Voice name (alloy, echo, fable, onyx, nova, shimmer).

        Returns:
            Audio bytes in MP3 format.
        """
        response = await self._client.audio.speech.create(model="tts-1", voice=voice, input=text)
        audio_data = response.content
        logger.debug("openai_tts_complete", text_length=len(text), audio_size=len(audio_data))
        return audio_data
