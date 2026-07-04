"""Settings for the voice agents application."""

import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings


class STTSettings(BaseSettings):
    """Speech-to-text configuration."""
    provider: str = Field(default="deepgram")
    language: str = Field(default="en")
    model: str = Field(default="nova-2")
    sample_rate: int = Field(default=16000)
    channels: int = Field(default=1)
    encoding: str = Field(default="linear16")


class TTSSettings(BaseSettings):
    """Text-to-speech configuration."""
    provider: str = Field(default="elevenlabs")
    voice_id: str = Field(default="21m00Tcm4TlvDq8ikWAM")
    model: str = Field(default="eleven_turbo_v2_5")
    output_format: str = Field(default="mp3_44100_128")
    stability: float = Field(default=0.5)
    similarity_boost: float = Field(default=0.75)


class LLMSettings(BaseSettings):
    """LLM configuration for conversation processing."""
    provider: str = Field(default="anthropic")
    model: str = Field(default="claude-sonnet-4-20250514")
    temperature: float = Field(default=0.7)
    max_tokens: int = Field(default=1024)
    system_message: str = Field(default="You are a helpful voice assistant. Keep responses concise and conversational.")


class ConversationSettings(BaseSettings):
    """Conversation management settings."""
    silence_threshold_ms: int = Field(default=1500)
    max_turns: int = Field(default=50)
    interrupt_enabled: bool = Field(default=True)
    greeting: str = Field(default="Hello! How can I help you today?")


class RAGSettings(BaseSettings):
    """Voice-enabled RAG configuration."""
    enabled: bool = Field(default=False)
    collection_name: str = Field(default="voice_docs")
    top_k: int = Field(default=3)


class APISettings(BaseSettings):
    """API configuration."""
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    reload: bool = Field(default=False)


class LoggingSettings(BaseSettings):
    """Logging configuration."""
    level: str = Field(default="INFO")
    format: str = Field(default="json")
    file: str = Field(default="logs/app.log")


class Settings(BaseSettings):
    """Root settings."""
    stt: STTSettings = Field(default_factory=STTSettings)
    tts: TTSSettings = Field(default_factory=TTSSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    conversation: ConversationSettings = Field(default_factory=ConversationSettings)
    rag: RAGSettings = Field(default_factory=RAGSettings)
    api: APISettings = Field(default_factory=APISettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    anthropic_api_key: str = Field(default="")
    openai_api_key: str = Field(default="")
    deepgram_api_key: str = Field(default="")
    elevenlabs_api_key: str = Field(default="")

    model_config = {"env_prefix": "", "env_nested_delimiter": "__"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache settings."""
    env = os.getenv("APP_ENV", "development")
    config_dir = Path(__file__).parent.parent.parent.parent / "config"
    env_map = {"development": "dev", "production": "prod"}
    suffix = env_map.get(env, "")
    config_file = config_dir / f"application-{suffix}.yaml" if suffix else config_dir / "application.yaml"
    if not config_file.exists():
        config_file = config_dir / "application.yaml"
    cfg = {}
    if config_file.exists():
        with open(config_file) as f:
            cfg = yaml.safe_load(f) or {}
    return Settings(
        stt=STTSettings(**cfg.get("stt", {})) if cfg.get("stt") else STTSettings(),
        tts=TTSSettings(**cfg.get("tts", {})) if cfg.get("tts") else TTSSettings(),
        llm=LLMSettings(**cfg.get("llm", {})) if cfg.get("llm") else LLMSettings(),
        conversation=ConversationSettings(**cfg.get("conversation", {})) if cfg.get("conversation") else ConversationSettings(),
        rag=RAGSettings(**cfg.get("rag", {})) if cfg.get("rag") else RAGSettings(),
        api=APISettings(**cfg.get("api", {})) if cfg.get("api") else APISettings(),
        logging=LoggingSettings(**cfg.get("logging", {})) if cfg.get("logging") else LoggingSettings(),
    )
