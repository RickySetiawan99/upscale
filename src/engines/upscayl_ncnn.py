"""Subprocess wrapper for upscayl-bin (Real-ESRGAN NCNN Vulkan/Metal)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from src.config import get_settings

DEFAULT_PHOTO_MODEL = "upscayl-standard-4x"
DEFAULT_ILLUSTRATION_MODEL = "ultrasharp-4x"

RECOMMENDED_MODELS = (
    ("upscayl-standard-4x", "General Photos & Commercial Scenes (4x)"),
    ("ultrasharp-4x", "Sharp Illustrations, Product & Cutouts (4x)"),
    ("remacri-4x", "Natural Textures & Portraits (4x)"),
    ("digital-art-4x", "Digital Art & Flat Motion Stills (4x)"),
)


class UpscaylError(RuntimeError):
    """Raised when upscayl-bin fails or is unavailable."""


def get_binary_path() -> Path:
    return get_settings().bin_dir / "upscayl-bin"


def get_models_dir() -> Path:
    return get_settings().models_dir


def list_models(models_dir: Path | None = None) -> list[str]:
    """Return model names that have both .param and .bin present."""
    mdir = models_dir or get_models_dir()
    if not mdir.exists():
        return []
    params = {p.stem for p in mdir.glob("*.param") if p.stat().st_size > 0}
    bins = {p.stem for p in mdir.glob("*.bin") if p.stat().st_size > 0}
    return sorted(params & bins)


def resolve_model_name(requested: str | None, models_dir: Path | None = None) -> str:
    """Resolve requested model or alias cleanly against installed NCNN models."""
    available = list_models(models_dir)
    if not available:
        raise UpscaylError("No NCNN models installed in models/. Run `uv run stock-studio setup-engine`.")

    aliases = {
        "realesrgan-x4plus": DEFAULT_PHOTO_MODEL,
        "realesrgan-x4plus-anime": "digital-art-4x",
    }
    candidate = aliases.get(requested or "", requested or DEFAULT_PHOTO_MODEL)
    if candidate in available:
        return candidate
    if DEFAULT_PHOTO_MODEL in available:
        return DEFAULT_PHOTO_MODEL
    return available[0]


def is_available() -> bool:
    """Return True if upscayl-bin exists, is executable, and at least one model is installed."""
    binary = get_binary_path()
    return binary.exists() and binary.is_file() and bool(list_models())


def upscale_file(
    input_path: Path,
    output_path: Path,
    model: str = DEFAULT_PHOTO_MODEL,
    scale: int = 4,
    tile_size: int = 0,
    fmt: str = "png",
    timeout: int = 300,
) -> dict:
    """Run upscayl-bin on a single image file or directory of frames."""
    binary = get_binary_path()
    models_dir = get_models_dir()
    if not binary.exists():
        raise UpscaylError(f"upscayl-bin not found at {binary}. Run setup_upscayl_bin.py first.")

    chosen_model = resolve_model_name(model, models_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(binary),
        "-i", str(input_path),
        "-o", str(output_path),
        "-m", str(models_dir),
        "-n", chosen_model,
        "-s", str(scale),
        "-f", fmt,
    ]
    if tile_size > 0:
        cmd.extend(["-t", str(tile_size)])

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise UpscaylError(f"upscayl-bin failed (code {res.returncode}): {res.stderr.strip() or res.stdout.strip()}")

    if input_path.is_file() and not output_path.exists():
        raise UpscaylError(f"upscayl-bin exited 0 without creating output {output_path}")

    return {
        "model": chosen_model,
        "scale": scale,
        "output": str(output_path),
        "stderr": res.stderr.strip(),
    }
