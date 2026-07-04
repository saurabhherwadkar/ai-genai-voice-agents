"""FastAPI + WebSocket router for voice agent endpoints."""

import base64

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from voice_agents.conversation.manager import ConversationManager
from voice_agents.pipeline.voice_pipeline import VoicePipeline
from voice_agents.rag.voice_rag import VoiceRAG
from voice_agents.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1/voice", tags=["voice"])

_pipeline = VoicePipeline()
_conversation = ConversationManager()
_rag = VoiceRAG()


@router.post("/process-audio")
async def process_audio(audio_base64: str) -> dict:
    """
    Process audio input through the full STT→LLM→TTS pipeline.

    Args:
        audio_base64: Base64-encoded audio data.

    Returns:
        Response text and base64-encoded audio response.
    """
    try:
        audio_data = base64.b64decode(audio_base64)
        result = await _pipeline.process_audio(audio_data)
        return {
            "transcription": result["transcription"],
            "response_text": result["text"],
            "response_audio_base64": base64.b64encode(result["audio"]).decode() if result["audio"] else "",
            "skipped": result["skipped"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/process-text")
async def process_text(text: str) -> dict:
    """Process text input through LLM→TTS pipeline (bypass STT)."""
    try:
        result = await _pipeline.process_text(text)
        return {
            "response_text": result["text"],
            "response_audio_base64": base64.b64encode(result["audio"]).decode() if result["audio"] else "",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.websocket("/ws")
async def websocket_voice(websocket: WebSocket) -> None:
    """
    WebSocket endpoint for real-time voice streaming.

    Accepts audio chunks, processes them through the pipeline,
    and streams back audio responses.
    """
    await websocket.accept()
    logger.info("websocket_connected")
    _conversation.start_listening()

    try:
        while True:
            # Receive audio chunk from client
            data = await websocket.receive_bytes()
            _conversation.audio_received()

            # Check if silence indicates end of user turn
            if _conversation.is_silence_detected():
                _conversation.start_processing()

                # Process accumulated audio
                result = await _pipeline.process_audio(data)

                if not result["skipped"]:
                    _conversation.start_speaking()
                    # Send response audio back
                    await websocket.send_json({
                        "type": "response",
                        "text": result["text"],
                        "transcription": result["transcription"],
                    })
                    if result["audio"]:
                        await websocket.send_bytes(result["audio"])
                    _conversation.finish_speaking()

                # Check turn limits
                if _conversation.is_max_turns_reached():
                    await websocket.send_json({"type": "end", "reason": "max_turns"})
                    break

    except WebSocketDisconnect:
        logger.info("websocket_disconnected")
    except Exception as e:
        logger.error("websocket_error", error=str(e))
    finally:
        _conversation.reset()


@router.post("/rag/add-document")
async def add_document(title: str, content: str) -> dict:
    """Add a document to the voice RAG collection."""
    _rag.add_document(title, content)
    return {"added": True, "title": title, "total_documents": _rag.get_document_count()}


@router.post("/rag/query")
async def rag_query(question: str) -> dict:
    """Query documents via text (voice transcription passes through here)."""
    response = await _rag.query(question)
    return {"question": question, "answer": response}


@router.post("/reset")
async def reset_conversation() -> dict:
    """Reset conversation state and history."""
    _pipeline.reset()
    _conversation.reset()
    return {"reset": True}


@router.get("/health")
async def health() -> dict:
    """Health check."""
    return {"status": "healthy", "service": "voice-agents"}
