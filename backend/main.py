"""
FastAPI Backend Server for Dental Caries Clinical AI & Gemini Assistant
Provides secure server-side Gemini API mediation, health checks, and case-aware chat endpoints.
"""

import os
import json
import logging
import asyncio
from datetime import datetime, timezone
from typing import Optional, Dict, Any
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load server environment variables
load_dotenv()

from backend.gemini_service import gemini_service
from backend.inference_service import inference_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("dental_ai.server")

app = FastAPI(
    title="Dental Caries Clinical AI Backend",
    version="2.4.0",
    description="Secure backend server for Dental Caries Segmentation & Gemini Clinical AI Assistant"
)

# Enable CORS for frontend development and production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request / Response Schemas
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User prompt or question")
    session_id: Optional[str] = Field(default="default_session", description="Unique session identifier for multi-turn history")
    mode: Optional[str] = Field(default="standard", description="'standard', 'simple', or 'technical'")
    case_context: Optional[Dict[str, Any]] = Field(default=None, description="Current MLUA case results and model metadata (PHI-free)")

class ClearSessionRequest(BaseModel):
    session_id: str


# In-memory store for analyses executed by the live PyTorch backend
_analysis_store: Dict[str, Dict[str, Any]] = {}


@app.get("/api/health")
@app.get("/api/chat/health")
async def health_check():
    """Health check endpoint confirming server status and Gemini readiness."""
    has_api_key = bool(os.getenv("GEMINI_API_KEY", "").strip() and os.getenv("GEMINI_API_KEY") != "your_gemini_api_key_here")
    checkpoint_ready = inference_service.is_checkpoint_available()
    return {
        "status": "ONLINE",
        "service": "Dental Caries Clinical AI Service",
        "version": "2.4.0",
        "device": inference_service.device_label,
        "model_checkpoint": "EXP-MLUA-003_E75_BEST.pth",
        "checkpoint_available": checkpoint_ready,
        "selected_epoch": 75,
        "completed_training_epochs": 78,
        "production_threshold": 0.50,
        "gemini_assistant": {
            "configured": has_api_key,
            "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            "api_approach": "google-genai Interactions & Models API",
            "status": "READY" if has_api_key else "STANDBY (Set GEMINI_API_KEY in server .env)"
        }
    }


@app.post("/api/analyze")
async def analyze_radiograph_endpoint(
    file: UploadFile = File(...),
    threshold: float = Form(0.50),
):
    """Run real MLUA ResNet-34 + FPN 21-patch segmentation on an uploaded panoramic radiograph."""
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = await asyncio.to_thread(
            inference_service.analyze,
            image_bytes,
            file.filename or "radiograph.png",
            threshold,
        )
        _analysis_store[result["id"]] = result
        return result
    except FileNotFoundError as exc:
        logger.error("Checkpoint missing for /api/analyze: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.error("Inference error in /api/analyze: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")


@app.get("/api/history/{analysis_id}")
async def get_analysis_endpoint(analysis_id: str):
    """Retrieve a backend-analyzed radiograph result by ID."""
    if analysis_id not in _analysis_store:
        raise HTTPException(status_code=404, detail="Analysis not found on backend store.")
    return _analysis_store[analysis_id]


@app.post("/api/history/{analysis_id}/review")
async def save_review_endpoint(analysis_id: str, review_data: Dict[str, Any]):
    """Attach clinician review metadata to a stored backend analysis."""
    if analysis_id not in _analysis_store:
        raise HTTPException(status_code=404, detail="Analysis not found on backend store.")
    updated_review = {
        **review_data,
        "isVerified": True,
        "verifiedAt": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
    _analysis_store[analysis_id]["clinicalReview"] = updated_review
    return {"status": "saved", "clinicalReview": updated_review}


@app.delete("/api/history/{analysis_id}")
async def delete_analysis_endpoint(analysis_id: str):
    """Remove an analysis from the backend store."""
    _analysis_store.pop(analysis_id, None)
    return {"status": "deleted", "id": analysis_id}

@app.post("/api/chat")
@app.post("/api/assistant/chat")
async def chat_endpoint(request: ChatRequest):
    """
    Context-aware conversational assistant endpoint.
    Securely routes user questions to Gemini with dynamic MLUA case context.
    """
    if not request.message or not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    try:
        response = await gemini_service.chat(
            message=request.message.strip(),
            session_id=request.session_id or "default_session",
            case_context=request.case_context,
            mode=request.mode or "standard"
        )
        return response
    except Exception as e:
        logger.error("Chat endpoint error: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error while processing assistant query.")

@app.post("/api/chat/stream")
async def chat_stream_endpoint(request: ChatRequest):
    """
    Streaming chat endpoint for progressive token delivery.
    """
    if not request.message or not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    async def event_generator():
        try:
            response = await gemini_service.chat(
                message=request.message.strip(),
                session_id=request.session_id or "default_session",
                case_context=request.case_context,
                mode=request.mode or "standard"
            )
            full_text = response.get("text", "")
            # Stream words with slight delay for smooth interactive typing
            words = full_text.split(" ")
            for i, word in enumerate(words):
                chunk = word + (" " if i < len(words) - 1 else "")
                yield f"data: {json.dumps({'chunk': chunk, 'done': False}, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.015)
            yield f"data: {json.dumps({'done': True, 'full_text': full_text}, ensure_ascii=False)}\n\n"
        except Exception as e:
            logger.error("Stream error: %s", e)
            yield f"data: {json.dumps({'error': 'Streaming interrupted', 'done': True})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.post("/api/chat/clear")
async def clear_session_endpoint(request: ClearSessionRequest):
    """Clears history and context for the specified chat session."""
    gemini_service.clear_session(request.session_id)
    return {"status": "cleared", "session_id": request.session_id}

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    logger.info("Starting Dental Caries AI server on %s:%d", host, port)
    uvicorn.run("backend.main:app", host=host, port=port, reload=True)
