"""Speech-to-text providers module."""
from voice_agents.stt.deepgram_provider import DeepgramSTT
from voice_agents.stt.whisper_provider import WhisperSTT
__all__ = ["DeepgramSTT", "WhisperSTT"]
