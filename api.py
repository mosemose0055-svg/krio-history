"""FastAPI backend for the Sierra Leone History RAG & Voice Assistant."""

import base64
import os
from pathlib import Path
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag import MODEL, answer_question
from voice import synthesize_speech, transcribe_audio

app = FastAPI(title="Sierra Leone History RAG API", version="1.0.0")

cors_origins = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in cors_origins if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    """Single conversation turn."""

    role: str
    content: str


class ChatRequest(BaseModel):
    """Request body for text-based RAG queries."""

    question: str = Field(..., min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    use_rerank: bool = True
    tts: bool = False


class SourceChunk(BaseModel):
    """Retrieved source chunk returned alongside an answer."""

    source: str
    period: str = ""
    excerpt: str


class ChatResponse(BaseModel):
    """Response payload for chat and voice endpoints."""

    answer: str
    sources: list[SourceChunk]
    transcript: str | None = None
    audio_base64: str | None = None


def _encode_tts(text: str, enabled: bool) -> str | None:
    """Synthesize MP3 speech and return it base64-encoded when requested."""
    if not enabled or not text.strip():
        return None
    audio_path: str | None = None
    try:
        audio_path = synthesize_speech(text)
        if not audio_path:
            return None
        return base64.b64encode(Path(audio_path).read_bytes()).decode("utf-8")
    except Exception:
        return None
    finally:
        if audio_path:
            Path(audio_path).unlink(missing_ok=True)


def _format_sources(chunks) -> list[SourceChunk]:
    """Convert retrieved Result objects into compact API source summaries."""
    return [
        SourceChunk(
            source=chunk.metadata.get("source", "Unknown source"),
            period=chunk.metadata.get("type", ""),
            excerpt=chunk.page_content[:500].strip(),
        )
        for chunk in chunks
    ]


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint for Railway and uptime monitors."""
    return {"status": "ok", "model": MODEL}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    """Answer a text question using Pinecone retrieval and the configured LLM."""
    history = [{"role": m.role, "content": m.content} for m in payload.history]
    try:
        answer, chunks = answer_question(
            payload.question, history=history, use_rerank=payload.use_rerank
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM/RAG error: {exc}") from exc

    return ChatResponse(
        answer=answer,
        sources=_format_sources(chunks),
        audio_base64=_encode_tts(answer, payload.tts),
    )


@app.post("/voice", response_model=ChatResponse)
async def voice(
    audio: UploadFile = File(...),
    use_rerank: bool = Form(True),
    tts: bool = Form(True),
) -> ChatResponse:
    """Transcribe uploaded audio with Faster-Whisper and answer via RAG."""
    suffix = Path(audio.filename or "audio.wav").suffix or ".wav"
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await audio.read())
            tmp_path = tmp.name

        transcript = transcribe_audio(tmp_path)
        if not transcript:
            raise HTTPException(status_code=400, detail="No speech detected in audio.")

        answer, chunks = answer_question(transcript, use_rerank=use_rerank)
        return ChatResponse(
            transcript=transcript,
            answer=answer,
            sources=_format_sources(chunks),
            audio_base64=_encode_tts(answer, tts),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Voice/RAG error: {exc}") from exc
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)
