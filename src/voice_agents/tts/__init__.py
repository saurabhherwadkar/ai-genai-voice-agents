"""Text-to-speech providers module."""
from voice_agents.tts.elevenlabs_provider import ElevenLabsTTS
from voice_agents.tts.openai_provider import OpenAITTS
__all__ = ["ElevenLabsTTS", "OpenAITTS"]
