"""Streaming multilingual Text-to-Speech route."""

import asyncio
from typing import Optional

from aiohttp import ClientError
from edge_tts.exceptions import EdgeTTSException
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.api import tts_service
from src.api.tts_service import clean_markdown

router = APIRouter()


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    voice: Optional[str] = Field(default=None, min_length=1, max_length=100)
    speed: float = Field(default=0.9, ge=0.5, le=2.0)


@router.post(
    "/tts",
    summary="Convert text to speech",
    responses={200: {"content": {"audio/mpeg": {}}}},
)
async def text_to_speech(req: TTSRequest):
    from src.api import conn

    text = clean_markdown(req.text)
    if not text:
        raise HTTPException(status_code=422, detail="Text contains no speakable content.")

    voice = tts_service.resolve_tts_voice(text, req.voice)
    provider = conn.get_tts_provider()
    cache_path = tts_service.cache_path_for(provider, text, voice, req.speed)
    try:
        if cache_path.is_file() and cache_path.stat().st_size > 0:
            tts_service.touch_cache_entry(cache_path)
            return FileResponse(
                cache_path,
                media_type=provider.media_type(),
                headers={"X-TTS-Cache": "HIT", "X-TTS-Voice": voice},
            )
    except OSError:
        pass

    audio = None
    try:
        audio = provider.stream(text, voice, req.speed)
        first_chunk = await anext(audio)
    except StopAsyncIteration as exc:
        raise HTTPException(status_code=502, detail="The TTS service returned no audio.") from exc
    except NotImplementedError as exc:
        conn.issue_logger.error("Configured TTS backend is not implemented")
        raise HTTPException(status_code=503, detail="The configured TTS backend is not available.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid TTS voice or settings.") from exc
    except (ClientError, EdgeTTSException, asyncio.TimeoutError, OSError) as exc:
        conn.issue_logger.error("TTS service failed: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="The TTS service is unavailable.") from exc

    max_cache_bytes, _ = tts_service.get_cache_limits()

    async def stream_audio():
        buffer = bytearray()
        cacheable = len(first_chunk) <= max_cache_bytes
        if cacheable:
            buffer.extend(first_chunk)
        completed = False
        try:
            yield first_chunk
            async for chunk in audio:
                if cacheable:
                    if len(buffer) + len(chunk) <= max_cache_bytes:
                        buffer.extend(chunk)
                    else:
                        cacheable = False
                        buffer.clear()
                yield chunk
            completed = True
        except (ClientError, EdgeTTSException, asyncio.TimeoutError, OSError) as exc:
            conn.issue_logger.error("TTS audio stream failed: %s", type(exc).__name__)
            raise
        finally:
            await audio.aclose()
            if completed and cacheable and buffer:
                try:
                    tts_service.save_cache_bytes(cache_path, bytes(buffer))
                except OSError:
                    pass

    return StreamingResponse(
        stream_audio(),
        media_type=provider.media_type(),
        headers={"X-TTS-Cache": "MISS", "X-TTS-Voice": voice},
    )
