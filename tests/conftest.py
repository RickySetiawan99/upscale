"""Shared pytest fixtures for Stock Studio tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.engines.image_pipeline import SRGB_ICC_BYTES


@pytest.fixture
def sample_small_rgb_png(tmp_path: Path) -> Path:
    """Create a 256x256 textured RGB PNG (< 4 MP) for AI upscaling tests."""
    img = Image.new("RGB", (256, 256), (30, 60, 110))
    draw = ImageDraw.Draw(img)
    draw.rectangle([24, 24, 232, 232], fill=(220, 175, 90), outline=(255, 255, 255), width=4)
    draw.ellipse([64, 64, 192, 192], fill=(40, 140, 120))
    out = tmp_path / "sample_small_rgb.png"
    img.save(out, format="PNG")
    return out


@pytest.fixture
def sample_small_rgba_png(tmp_path: Path) -> Path:
    """Create a 256x256 RGBA PNG with sharp cutout, slight alpha dust, and solid interior."""
    arr = np.zeros((256, 256, 4), dtype=np.uint8)
    # Solid foreground object
    arr[48:208, 48:208] = [210, 85, 65, 255]
    # Slight near-solid alpha imperfection (252) + faint alpha dust (4)
    arr[60:80, 60:80, 3] = 252
    arr[5:25, 5:25] = [10, 10, 10, 4]
    out = tmp_path / "sample_cutout.png"
    Image.fromarray(arr, mode="RGBA").save(out, format="PNG")
    return out


@pytest.fixture
def sample_4k_jpg(tmp_path: Path) -> Path:
    """Create an already-compliant >4MP natural-gradient sharp JPEG (2560x1920 = 4.92 MP)."""
    yy, xx = np.mgrid[0:1920, 0:2560]
    r = ((xx / 2560.0) * 180 + 35).astype(np.uint8)
    g = ((yy / 1920.0) * 160 + 40).astype(np.uint8)
    b = (120 + 60 * np.sin(xx / 180.0)).astype(np.uint8)
    arr = np.stack([r, g, b], axis=2)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([320, 280, 2240, 1640], outline=(245, 245, 245), width=14)
    draw.ellipse([860, 520, 1700, 1360], fill=(220, 145, 55), outline=(25, 35, 60), width=12)
    out = tmp_path / "sharp_4k_photo.jpg"
    img.save(out, format="JPEG", quality=95, icc_profile=SRGB_ICC_BYTES)
    return out


@pytest.fixture
def sample_mp4_1080p(tmp_path: Path) -> Path:
    """Generate a synthetic 6-second 1920x1080 30fps testsrc MP4 with silent audio track."""
    out = tmp_path / "motion_clip.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=6",
        "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=6",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-b:v", "4M",
        "-c:a", "aac", "-shortest",
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        pytest.skip(f"Could not generate synthetic video fixture: {res.stderr}")
    return out
