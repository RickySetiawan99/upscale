"""Centralized configuration for Stock Studio."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

BIN_DIR = ROOT_DIR / "bin"
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
STORAGE_DIR = ROOT_DIR / "storage"
TEMPLATES_DIR = ROOT_DIR / "templates"

for _d in (BIN_DIR, MODELS_DIR, DATA_DIR, STORAGE_DIR, TEMPLATES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

# Adobe Stock hard compliance constraints
ADOBE_MIN_PIXELS = 4_000_000
ADOBE_MAX_PIXELS = 100_000_000
ADOBE_MAX_IMAGE_BYTES = 45 * 1024 * 1024
ADOBE_MAX_VIDEO_BYTES = 3900 * 1024 * 1024
ADOBE_MIN_VIDEO_DURATION = 5.0
ADOBE_MAX_VIDEO_DURATION = 60.0
ADOBE_ALLOWED_VIDEO_CODECS = {"h264", "prores", "mpeg2video", "mpeg4", "mjpeg"}
ADOBE_ALLOWED_VIDEO_FPS = (23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0)
ADOBE_MAX_KEYWORDS = 49
ADOBE_MAX_TITLE_LEN = 200
ADOBE_RECOMMENDED_TITLE_LEN = 70


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    root_dir: Path = ROOT_DIR
    bin_dir: Path = BIN_DIR
    models_dir: Path = MODELS_DIR
    data_dir: Path = DATA_DIR
    storage_dir: Path = STORAGE_DIR
    templates_dir: Path = TEMPLATES_DIR
    db_path: Path = DATA_DIR / "portfolio.db"

    host: str = os.environ.get("HOST", "127.0.0.1")
    port: int = _env_int("PORT", 8105)

    metadata_provider: str = os.environ.get("METADATA_PROVIDER", "auto").strip().lower()
    ollama_url: str = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    ollama_vision_model: str = os.environ.get("OLLAMA_VISION_MODEL", "qwen2.5vl:3b").strip()

    openai_compat_url: str = os.environ.get("OPENAI_COMPAT_URL", "").rstrip("/")
    openai_compat_api_key: str = os.environ.get("OPENAI_COMPAT_API_KEY", "").strip()
    openai_compat_model: str = os.environ.get("OPENAI_COMPAT_MODEL", "").strip()

    gemini_api_key: str = os.environ.get("GEMINI_API_KEY", "").strip()
    gemini_model: str = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()

    enable_clip: bool = _env_bool("ENABLE_CLIP", False)

    max_files_per_batch: int = _env_int("MAX_FILES_PER_BATCH", 30)
    max_image_file_bytes: int = _env_int("MAX_IMAGE_FILE_MB", 50) * 1024 * 1024
    max_video_file_bytes: int = _env_int("MAX_VIDEO_FILE_MB", 500) * 1024 * 1024
    max_batch_bytes: int = _env_int("MAX_BATCH_MB", 2048) * 1024 * 1024
    batch_ttl_minutes: int = _env_int("BATCH_TTL_MINUTES", 10)
    adobe_max_filename_len: int = _env_int("ADOBE_MAX_FILENAME_LEN", 30)
    target_max_mp: float = _env_float("TARGET_MAX_MP", 24.0)
    target_video_bitrate_mbps: int = _env_int("TARGET_VIDEO_BITRATE_MBPS", 20)
    similarity_phash_threshold: int = _env_int("SIMILARITY_PHASH_THRESHOLD", 10)
    similarity_combined_threshold: float = _env_float("SIMILARITY_COMBINED_THRESHOLD", 0.85)


def get_settings() -> Settings:
    """Return current settings hydrated from environment."""
    return Settings()
