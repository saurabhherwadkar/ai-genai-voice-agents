"""ElevenLabs TTS provider for high-quality voice synthesis."""

import httpx

from voice_agents.config.settings import get_settings
from voice_agents.utils.logger import get_logger

logger = get_logger(__name__)


class ElevenLabsTTS:
    """
    ElevenLabs text-to-speech provider.

    Generates natural-sounding speech with configurable voice, stability, and speed.
    """

    def __init__(self) -> None:
        """Initialize ElevenLabs TTS client."""
        self._settings = get_settings()
        self._api_key = self._settings.elevenlabs_api_key
        self._voice_id = self._settings.tts.voice_id
        self._model = self._settings.tts.model

    async def synthesize(self, text: str, voice_id: str | None = None) -> bytes:
        """
        Synthesize text to speech audio bytes.

        Args:
            text: Text to convert to speech.
            voice_id: Optional voice ID override.

        Returns:
            Audio data as bytes (MP3 format).
        """
        vid = voice_id or self._voice_id
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{vid}"

        headers = {
            "xi-api-key": self._api_key,
            "Content-Type": "application/json",
        }

        payload = {
            "text": text,
            "model_id": self._model,
            "voice_settings": {
                "stability": self._settings.tts.stability,
                "similarity_boost": self._settings.tts.similarity_boost,
            },
        }

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()

        logger.debug("tts_synthesis_complete", text_length=len(text), audio_size=len(response.content))
        return response.content

    async def synthesize_stream(self, text: str, voice_id: str | None = None):
        """
        Stream synthesized speech for low-latency playback.

        Args:
            text: Text to convert to speech.
            voice_id: Optional voice ID override.

        Yields:
            Audio data chunks as bytes.
        """
        vid = voice_id or self._voice_id
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{vid}/stream"

        headers = {
            "xi-api-key": self._api_key,
            "Content-Type": "application/json",
        }

        payload = {
            "text": text,
            "model_id": self._model,
            "voice_settings": {
                "stability": self._settings.tts.stability,
                "similarity_boost": self._settings.tts.similarity_boost,
            },
        }

        async with httpx.AsyncClient(timeout=30) as client:
            async with client.stream("POST", url, json=payload, headers=headers) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes(chunk_size=4096):
                    yield chunk
