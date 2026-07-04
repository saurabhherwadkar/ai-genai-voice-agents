"""Pydantic schemas for voice agent data models."""

from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field


class AudioChunk(BaseModel):
    """A chunk of audio data for streaming."""
    data: bytes = Field(description="Raw audio bytes")
    sample_rate: int = Field(default=16000)
    channels: int = Field(default=1)
    is_final: bool = Field(default=False, description="Whether this is the last chunk")


class TranscriptionResult(BaseModel):
    """Result from speech-to-text transcription."""
    text: str = Field(description="Transcribed text")
    confidence: float = Field(default=0.0, description="Confidence score 0-1")
    is_final: bool = Field(default=True, description="Whether transcription is final")
    language: str = Field(default="en")
    duration_ms: float = Field(default=0.0, description="Audio duration processed")


class TTSRequest(BaseModel):
    """Request for text-to-speech synthesis."""
    text: str = Field(description="Text to synthesize")
    voice_id: str | None = Field(default=None, description="Voice ID override")
    speed: float = Field(default=1.0, description="Speech speed multiplier")


class ConversationTurn(BaseModel):
    """A single turn in the voice conversation."""
    role: str = Field(description="user or assistant")
    text: str = Field(description="Content of this turn")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    audio_duration_ms: float = Field(default=0.0)
    was_interrupted: bool = Field(default=False)


class ConversationState(str, Enum):
    """States of the voice conversation."""
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"


class VoiceSession(BaseModel):
    """A complete voice conversation session."""
    session_id: str = Field(description="Unique session ID")
    state: ConversationState = Field(default=ConversationState.IDLE)
    turns: list[ConversationTurn] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=datetime.utcnow)
    ended_at: datetime | None = Field(default=None)
    total_audio_ms: float = Field(default=0.0)
