"""Voice transcription (STT) and speech synthesis (TTS) helpers."""

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import tempfile

import edge_tts
import requests
from dotenv import load_dotenv

load_dotenv(override=True)

DEFAULT_FASTER_WHISPER_URL = "https://api.runpod.ai/v2/nug0xjqhkr0vcx/runsync"
DEFAULT_TTS_VOICE = "en-US-AriaNeural"


def transcribe_audio(audio_path: str, model: str = "turbo") -> str:
    """Transcribe an audio file using the configured RunPod Faster-Whisper endpoint."""
    api_key = os.getenv("FASTER_WHISPER_API_KEY") or os.getenv("RUNPOD_API_KEY")
    api_url = os.getenv("FASTER_WHISPER_API_URL", DEFAULT_FASTER_WHISPER_URL)

    if not api_key:
        raise ValueError("Missing FASTER_WHISPER_API_KEY in .env.")

    audio_bytes = Path(audio_path).read_bytes()
    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

    response = requests.post(
        api_url,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "input": {
                "audio_base64": audio_b64,
                "model": model,
                "transcription": "plain text",
            }
        },
        timeout=120,
    )
    response.raise_for_status()
    payload = response.json()

    output = payload.get("output", {})
    if isinstance(output, dict):
        if "transcription" in output:
            return str(output["transcription"]).strip()
        if "text" in output:
            return str(output["text"]).strip()
        segments = output.get("segments", [])
        if segments:
            return " ".join(str(seg.get("text", "")).strip() for seg in segments).strip()
    return str(output).strip()


def _clean_for_speech(text: str) -> str:
    """Strip common Markdown formatting so TTS reads the response naturally."""
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    cleaned = re.sub(r"[#*_`~>]+", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


async def _save_tts_audio(text: str, voice: str, output_path: str) -> None:
    """Generate an MP3 file from text using edge-tts."""
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)


def synthesize_speech(text: str, voice: str | None = None) -> str | None:
    """Convert text to an MP3 file via edge-tts and return the file path."""
    clean_text = _clean_for_speech(text)
    if not clean_text:
        return None

    selected_voice = voice or os.getenv("TTS_VOICE", DEFAULT_TTS_VOICE)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        output_path = tmp.name

    coro = _save_tts_audio(clean_text, selected_voice, output_path)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)
    else:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(asyncio.run, coro).result()

    return output_path
