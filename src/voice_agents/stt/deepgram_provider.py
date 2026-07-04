"""Deepgram STT provider for real-time speech transcription."""

import httpx

from voice_agents.config.settings import get_settings
from voice_agents.models.schemas import TranscriptionResult
from voice_agents.utils.logger import get_logger

logger = get_logger(__name__)


class DeepgramSTT:
    """
    Deepgram speech-to-text provider.

    Supports real-time streaming transcription via WebSocket
    and batch transcription via REST API.
    """

    def __init__(self) -> None:
        """Initialize Deepgram STT client."""
        self._settings = get_settings()
        self._api_key = self._settings.deepgram_api_key
        self._model = self._settings.stt.model
        self._language = self._settings.stt.language

    async def transcribe(self, audio_data: bytes) -> TranscriptionResult:
        """
        Transcribe audio data to text using Deepgram REST API.

        Args:
            audio_data: Raw audio bytes (PCM 16-bit).

        Returns:
            TranscriptionResult with transcribed text.
        """
        url = "https://api.deepgram.com/v1/listen"
        params = {
            "model": self._model,
            "language": self._language,
            "smart_format": "true",
            "punctuate": "true",
        }
        headers = {
            "Authorization": f"Token {self._api_key}",
            "Content-Type": "audio/raw",
        }

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(url, params=params, headers=headers, content=audio_data)
            response.raise_for_status()
            data = response.json()

        # Extract transcription from response
        channels = data.get("results", {}).get("channels", [])
        if channels:
            alternatives = channels[0].get("alternatives", [])
            if alternatives:
                transcript = alternatives[0].get("transcript", "")
                confidence = alternatives[0].get("confidence", 0.0)
                logger.debug("transcription_complete", text=transcript[:50], confidence=confidence)
                return TranscriptionResult(
                    text=transcript,
                    confidence=confidence,
                    is_final=True,
                    language=self._language,
                )

        return TranscriptionResult(text="", confidence=0.0, is_final=True)

    def get_websocket_url(self) -> str:
        """
        Get the WebSocket URL for streaming transcription.

        Returns:
            WebSocket endpoint URL with query parameters.
        """
        return (
            f"wss://api.deepgram.com/v1/listen?"
            f"model={self._model}&language={self._language}&punctuate=true&smart_format=true"
        )

    def get_websocket_headers(self) -> dict[str, str]:
        """Get headers for WebSocket connection."""
        return {"Authorization": f"Token {self._api_key}"}
