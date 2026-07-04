"""Main application entry point."""

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI

from voice_agents.api.router import router
from voice_agents.config.settings import get_settings

load_dotenv()


def create_app() -> FastAPI:
    """Create the FastAPI application."""
    app = FastAPI(title="Voice Agents API", description="Real-time voice AI agent with STT-LLM-TTS", version="1.0.0")
    app.include_router(router)
    return app


app = create_app()

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run("voice_agents.main:app", host=settings.api.host, port=settings.api.port, reload=settings.api.reload)
