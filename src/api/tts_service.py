import asyncio
import hashlib
import os
import re
import socket
import time
import unicodedata
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import AsyncGenerator

import aiohttp
from aiohttp import ClientError
import edge_tts
from edge_tts.exceptions import EdgeTTSException

from src.core.text_utils import normalize_markdown_for_speech

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "tts_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_CACHE_MAX_MB = 50
DEFAULT_CACHE_MAX_FILES = 200
_STALE_TMP_SECONDS = 300
EDGE_CONNECT_TIMEOUT_SECONDS = 8
EDGE_RECEIVE_TIMEOUT_SECONDS = 20
EDGE_INNER_MAX_RETRIES = 1
EDGE_RETRY_BASE_DELAY_SECONDS = 0.35
_EDGE_RETRYABLE_ERRORS = (
    ClientError,
    EdgeTTSException,
    asyncio.TimeoutError,
    OSError,
)
_MEDIA_EXTENSIONS = {"audio/mpeg": ".mp3", "audio/wav": ".wav"}
_CACHE_EXTENSIONS = {".mp3", ".wav", ".bin"}
DEFAULT_ENGLISH_VOICE = "en-US-AriaNeural"
DEFAULT_VIETNAMESE_VOICE = "vi-VN-HoaiMyNeural"
_VIETNAMESE_UNIQUE_CHARS = frozenset(
    "đĐăĂơƠưƯ"
    "ạẠảẢấẤầẦẩẨẫẪậẬắẮằẰẳẲẵẴặẶ"
    "ẹẸẻẺẽẼếẾềỀểỂễỄệỆ"
    "ỉỈĩĨịỊ"
    "ọỌỏỎốỐồỒổỔỗỖộỘớỚờỜởỞỡỠợỢ"
    "ụỤủỦũŨứỨừỪửỬữỮựỰ"
    "ỳỲỷỶỹỸỵỴ"
)
_VIETNAMESE_DIACRITIC_CHARS = _VIETNAMESE_UNIQUE_CHARS | frozenset(
    "àáâãèéêìíòóôõùúýÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝ"
)
_VIETNAMESE_SHORT_CUES = frozenset(
    {
    "xin", "chào", "tôi", "bạn", "chúng", "ta", "không", "có", "cảm", "cám", 
    "vâng", "dạ", "đây", "đó", "là", "trước", "sau", "trong", "ngoài", "vừa", "mới", "rồi", "chưa"
    }
)


def is_vietnamese_text(text: str) -> bool:
    """Return True when the speakable text is predominantly Vietnamese."""
    normalized = unicodedata.normalize("NFC", text or "")
    words = re.findall(r"[^\W\d_]+", normalized, flags=re.UNICODE)
    if not words:
        return False
    unique_hits = sum(1 for char in normalized if char in _VIETNAMESE_UNIQUE_CHARS)
    diacritic_words = sum(
        1 for word in words if any(char in _VIETNAMESE_DIACRITIC_CHARS for char in word)
    )
    if unique_hits > 0:
        return len(words) <= 4 or (
            diacritic_words >= 2 and (diacritic_words / len(words)) >= 0.20
        )
    if diacritic_words > 0 and any(
        word.casefold() in _VIETNAMESE_SHORT_CUES for word in words
    ):
        return len(words) <= 4 or (diacritic_words / len(words)) >= 0.25
    return False


def resolve_tts_voice(text: str, requested_voice: str | None = None) -> str:
    """Pick an explicit voice when provided, otherwise auto-select Vietnamese or English."""
    if isinstance(requested_voice, str) and requested_voice.strip():
        return requested_voice.strip()
    if is_vietnamese_text(text):
        return os.getenv("TTS_VI_VOICE", "").strip() or DEFAULT_VIETNAMESE_VOICE
    return os.getenv("TTS_DEFAULT_VOICE", "").strip() or DEFAULT_ENGLISH_VOICE


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return max(value, minimum)


def get_cache_limits() -> tuple[int, int]:
    """Return (max_bytes, max_files) bounds for the on-disk TTS cache."""
    max_mb = _env_int("TTS_CACHE_MAX_MB", DEFAULT_CACHE_MAX_MB, minimum=0)
    max_files = _env_int("TTS_CACHE_MAX_FILES", DEFAULT_CACHE_MAX_FILES, minimum=0)
    return max_mb * 1024 * 1024, max_files


def clean_markdown(text: str) -> str:
    """Strip Markdown, URLs, and code blocks so Bavatini reads smoothly."""
    return normalize_markdown_for_speech(text)


class TTSProvider(ABC):
    @abstractmethod
    def media_type(self) -> str:
        pass

    @abstractmethod
    async def stream(self, text: str, voice: str, speed: float) -> AsyncGenerator[bytes, None]:
        pass


def _resolve_edge_ip_families() -> tuple[int, ...]:
    """Return ordered address families for Edge TTS connections."""
    mode = os.getenv("TTS_IP_FAMILY", "ipv4").strip().lower()
    if mode == "ipv6":
        return (socket.AF_INET6, socket.AF_INET6, socket.AF_UNSPEC)
    if mode in ("auto", "any"):
        return (socket.AF_UNSPEC, socket.AF_INET, socket.AF_UNSPEC)
    return (socket.AF_INET, socket.AF_INET, socket.AF_UNSPEC)


class EdgeTTSProvider(TTSProvider):
    """Phase 1: Free, zero-CPU Microsoft Neural voices (requires internet).""" 
    def __init__(
        self,
        connect_timeout: int = EDGE_CONNECT_TIMEOUT_SECONDS,
        receive_timeout: int = EDGE_RECEIVE_TIMEOUT_SECONDS,
        retry_delay: float = EDGE_RETRY_BASE_DELAY_SECONDS,
    ) -> None:
        self.connect_timeout = connect_timeout
        self.receive_timeout = receive_timeout
        self.retry_delay = retry_delay

    def media_type(self) -> str:
        return "audio/mpeg"

    def _speed_to_rate(self, speed: float) -> str:
        # Edge-TTS expects percentage strings like "+25%" or "-15%"
        pct = round((speed - 1.0) * 100)
        return f"{pct:+d}%"

    def _create_connector(self, family: int) -> aiohttp.TCPConnector:
        try:
            return aiohttp.TCPConnector(family=family, force_close=True)
        except Exception as e:
            print(f"Failed to create TCP connector for family {family}: {e}")
            raise

    async def stream(self, text: str, voice: str, speed: float) -> AsyncGenerator[bytes, None]:
        resolved_voice = resolve_tts_voice(text, voice)
        rate = self._speed_to_rate(speed)
        families = _resolve_edge_ip_families()
        for attempt, family in enumerate(families):
            yielded = False
            connector = self._create_connector(family)
            try:
                communicate = edge_tts.Communicate(
                    text=text,
                    voice=resolved_voice,
                    rate=rate,
                    connector=connector,
                    connect_timeout=self.connect_timeout,
                    receive_timeout=self.receive_timeout,
                    max_retries=EDGE_INNER_MAX_RETRIES,
                    retry_delay=self.retry_delay,
                )
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        yielded = True
                        yield chunk["data"]
                return
            except _EDGE_RETRYABLE_ERRORS:
                if yielded or attempt >= len(families) - 1:
                    raise
            finally:
                await connector.close()
            if self.retry_delay > 0:
                await asyncio.sleep(self.retry_delay * (attempt + 1))


class LocalTTSProvider(TTSProvider):
    """Phase 2 placeholder: drop in Kokoro-82M or Piper later."""

    def media_type(self) -> str:
        return "audio/wav"

    def stream(self, text: str, voice: str, speed: float) -> AsyncGenerator[bytes, None]:
        raise NotImplementedError("Swap in Kokoro-82M or Piper here when moving to local.")


def get_tts_provider() -> TTSProvider:
    backend = os.getenv("TTS_BACKEND", "edge").lower()
    if backend == "local":
        return LocalTTSProvider()
    return EdgeTTSProvider()


def cache_path_for(
    provider: TTSProvider,
    text: str,
    voice: str,
    speed: float,
    cache_dir: Path | None = None,
) -> Path:
    """Return the deterministic disk cache path for a synthesis request."""
    base_dir = CACHE_DIR if cache_dir is None else Path(cache_dir)
    key = f"{type(provider).__name__}|{provider.media_type()}|{voice}|{speed:.2f}|{text}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    ext = _MEDIA_EXTENSIONS.get(provider.media_type(), ".bin")
    return base_dir / f"{digest}{ext}"


def touch_cache_entry(path: Path) -> None:
    """Update access/modification timestamp for LRU eviction tracking."""
    try:
        os.utime(path, None)
    except OSError:
        pass


def prune_tts_cache(
    cache_dir: Path | None = None,
    max_bytes: int | None = None,
    max_files: int | None = None,
) -> tuple[int, int]:
    """Evict stale temp files and least-recently-used cache entries beyond bounds."""
    base_dir = CACHE_DIR if cache_dir is None else Path(cache_dir)
    if not base_dir.is_dir():
        return 0, 0
    default_bytes, default_files = get_cache_limits()
    eff_max_bytes = default_bytes if max_bytes is None else max(max_bytes, 0)
    eff_max_files = default_files if max_files is None else max(max_files, 0)

    now = time.time()
    removed = 0
    reclaimed = 0
    entries: list[tuple[int, int, Path]] = []
    for item in base_dir.iterdir():
        if not item.is_file():
            continue
        try:
            stat = item.stat()
        except OSError:
            continue
        if item.suffix == ".tmp":
            if now - stat.st_mtime >= _STALE_TMP_SECONDS:
                try:
                    item.unlink()
                    removed += 1
                    reclaimed += stat.st_size
                except OSError:
                    pass
            continue
        if item.suffix in _CACHE_EXTENSIONS:
            entries.append((stat.st_mtime_ns, stat.st_size, item))

    entries.sort(key=lambda entry: entry[0])
    total_bytes = sum(size for _, size, _ in entries)
    count = len(entries)
    for _, size, path in entries:
        if count <= eff_max_files and total_bytes <= eff_max_bytes:
            break
        try:
            path.unlink()
        except OSError:
            continue
        removed += 1
        reclaimed += size
        count -= 1
        total_bytes -= size
    return removed, reclaimed


def save_cache_bytes(
    target_path: Path,
    data: bytes,
    max_bytes: int | None = None,
    max_files: int | None = None,
) -> bool:
    """Atomically store completed TTS audio and prune the cache to configured bounds."""
    default_bytes, default_files = get_cache_limits()
    eff_max_bytes = default_bytes if max_bytes is None else max(max_bytes, 0)
    eff_max_files = default_files if max_files is None else max(max_files, 0)
    if not data or eff_max_files <= 0 or len(data) > eff_max_bytes:
        return False

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, target_path)
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False

    prune_tts_cache(
        target_path.parent,
        max_bytes=eff_max_bytes,
        max_files=eff_max_files,
    )
    return True