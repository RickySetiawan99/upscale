"""Tests for Quality Gate (JPG, PNG alpha, Video, Filename <= 30 chars, sharpness)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from src.engines.image_pipeline import SRGB_ICC_BYTES
from src.gates.quality_gate import evaluate_asset_quality


def test_quality_gate_passes_clean_4k_jpg(sample_4k_jpg: Path):
    res = evaluate_asset_quality(sample_4k_jpg)
    assert res["status"] == "PASS"
    assert not res["errors"]
    assert res["metrics"]["megapixels"] >= 4.0


def test_quality_gate_fails_dirty_png_alpha_and_long_filename(tmp_path: Path):
    # Create dirty semi-transparent PNG with missing sRGB & filename > 30 chars
    arr = np.full((2000, 2000, 4), 200, dtype=np.uint8)
    arr[:, :, 3] = 245  # 0% solid interior at 255 and 0 transparent background!
    bad_path = tmp_path / "this_filename_is_way_too_long_for_adobe_stock.png"
    Image.fromarray(arr, mode="RGBA").save(bad_path, format="PNG")

    res = evaluate_asset_quality(bad_path)
    assert res["status"] == "FAIL"
    joined = " | ".join(res["errors"])
    assert "30 chars" in joined
    assert "Missing ICC" in joined
    assert "no transparent pixels" in joined


def test_quality_gate_warns_blurry_image(sample_4k_jpg: Path, tmp_path: Path):
    with Image.open(sample_4k_jpg) as im:
        blurry = im.filter(ImageFilter.GaussianBlur(radius=12))
        blur_path = tmp_path / "blurry_4k.jpg"
        blurry.save(blur_path, format="JPEG", quality=92, icc_profile=SRGB_ICC_BYTES)

    res = evaluate_asset_quality(blur_path)
    assert res["status"] == "WARN"
    assert any("Low sharpness" in w for w in res["warnings"])


def test_quality_gate_checks_video(sample_mp4_1080p: Path):
    res = evaluate_asset_quality(sample_mp4_1080p)
    assert res["media_type"] == "video"
    # fixture has 4M bitrate + audio stream -> warnings present, zero hard errors
    assert not res["errors"]
    assert res["warnings"]
