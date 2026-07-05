# AI GenAI Voice Agents

Real-time voice AI agent framework with STT→LLM→TTS pipeline, WebSocket streaming, conversation management, and voice-enabled RAG.

## Key Learning Objectives

- Understand end-to-end speech-to-text (STT) integration using streaming providers like Deepgram Nova-2 and batch providers like OpenAI Whisper
- Implement text-to-speech (TTS) synthesis with multiple providers (ElevenLabs, OpenAI TTS-1) and learn trade-offs between latency, quality, and cost
- Build real-time audio streaming over WebSockets for low-latency bidirectional voice communication
- Design conversation state machines with turn-taking, silence detection, and user interrupt handling
- Orchestrate a full STT to LLM to TTS pipeline that chains audio input through language models to audio output seamlessly
- Apply voice UI patterns including barge-in support, graceful fallback between providers, and adaptive response timing
- Integrate LLMs (Claude, GPT) as the conversational reasoning layer within a voice agent architecture
- Implement voice-enabled Retrieval-Augmented Generation (RAG) for document question-answering through speech
- Structure a production-grade FastAPI application with async endpoints, dependency injection, and configuration management
- Deploy containerized voice agent services using Docker Compose with health checks and environment-based configuration

## Table of Contents

1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [Deployment](#deployment)
4. [API Reference](#api-reference)
5. [Testing](#testing)

---

## End-to-End Flow

```mermaid
graph TD
    A[User Speaks] --> B[Audio Capture]
    B --> C[WebSocket Stream]
    C --> D[STT Provider]
    
    D -->|Deepgram| D1[Nova-2 Real-time]
    D -->|Whisper| D2[OpenAI Whisper]
    
    D1 & D2 --> E[Transcribed Text]
    E --> F[Conversation Manager]
    
    F -->|Silence Detected| G[LLM Processing]
    F -->|Interrupt| H[Stop TTS Playback]
    
    G -->|Standard| I[Claude/GPT Response]
    G -->|RAG Mode| J[Retrieve Context → LLM]
    
    I & J --> K[Response Text]
    K --> L[TTS Provider]
    
    L -->|ElevenLabs| L1[Turbo v2.5]
    L -->|OpenAI TTS| L2[TTS-1]
    
    L1 & L2 --> M[Audio Response]
    M --> N[Stream to User]
    
    subgraph Conversation State
        O[IDLE] --> P[LISTENING]
        P --> Q[PROCESSING]
        Q --> R[SPEAKING]
        R --> P
        R -->|User Interrupt| S[INTERRUPTED]
        S --> P
    end
```

---

## Overview

| Component | Description |
|-----------|-------------|
| STT Providers | Deepgram Nova-2 (streaming) + OpenAI Whisper (batch) |
| TTS Providers | ElevenLabs Turbo v2.5 + OpenAI TTS-1 |
| LLM | Claude/GPT for conversational responses |
| Pipeline | Full STT→LLM→TTS orchestration |
| Conversation | Turn-taking, silence detection, interrupt handling |
| Voice RAG | Document Q&A via voice with retrieval |

---

## Project Structure

```
ai-genai-voice-agents/
├── src/voice_agents/
│   ├── api/router.py               # REST + WebSocket endpoints
│   ├── config/settings.py          # Configuration
│   ├── models/schemas.py           # Audio, turn, session models
│   ├── stt/
│   │   ├── deepgram_provider.py    # Deepgram STT
│   │   └── whisper_provider.py     # OpenAI Whisper STT
│   ├── tts/
│   │   ├── elevenlabs_provider.py  # ElevenLabs TTS
│   │   └── openai_provider.py      # OpenAI TTS
│   ├── llm/client.py              # Conversation LLM
│   ├── pipeline/voice_pipeline.py  # STT→LLM→TTS orchestration
│   ├── conversation/manager.py     # Turn-taking and state
│   ├── rag/voice_rag.py           # Voice-enabled RAG
│   └── main.py
├── tests/
├── config/
├── pyproject.toml
├── Dockerfile
└── docker-compose.yml
```

---

## Deployment

```bash
poetry install
cp .env.example .env
poetry run python -m uvicorn voice_agents.main:app --reload --port 8000
poetry run pytest
docker-compose up --build
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | /api/v1/voice/process-audio | Process audio through full pipeline |
| POST | /api/v1/voice/process-text | Text→LLM→TTS (bypass STT) |
| WS | /api/v1/voice/ws | Real-time WebSocket voice streaming |
| POST | /api/v1/voice/rag/add-document | Add document to RAG collection |
| POST | /api/v1/voice/rag/query | Query documents via text |
| POST | /api/v1/voice/reset | Reset conversation |
| GET | /api/v1/voice/health | Health check |

---

## Testing

```bash
poetry run pytest --cov=src/voice_agents --cov-report=term-missing
```
