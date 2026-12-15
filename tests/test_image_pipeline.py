"""Tests for Smart Image Pipeline (Smart Policy, sRGB ICC, PNG Alpha Matte Cleaner, EPS)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms

from src.engines.image_pipeline import clean_png_alpha, process_image


def test_smart_ai_upscales_small_image_with_srgb_icc(sample_small_rgb_png: Path, tmp_path: Path):
    out_path = tmp_path / "small_out.jpg"
    res = process_image(sample_small_rgb_png, out_path, engine_mode="smart_ai")

    assert res["upscaled"] is True
    assert res["engine_used"].startswith("upscayl:")
    assert res["final_mp"] >= 4.0

    with Image.open(res["output_path"]) as im:
        assert im.mode == "RGB"
        icc = im.info.get("icc_profile")
        assert icc is not None
        desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).lower()
        assert "srgb" in desc


def test_smart_ai_does_not_blindly_upscale_4k_image(sample_4k_jpg: Path, tmp_path: Path):
    out_path = tmp_path / "sharp_out.jpg"
    res = process_image(sample_4k_jpg, out_path, engine_mode="smart_ai")

    assert res["upscaled"] is False
    assert res["engine_used"] == "optimize_only"
    assert (res["final_w"], res["final_h"]) == (2560, 1920)


def test_png_alpha_cleaner_fixes_dust_and_interior_solidity(sample_small_rgba_png: Path, tmp_path: Path):
    with Image.open(sample_small_rgba_png) as raw:
        cleaned = clean_png_alpha(raw, edge_smooth="medium")
    alpha = np.asarray(cleaned.getchannel("A"))
    assert (alpha == 0).any()
    assert (alpha == 255).sum() >= (alpha >= 241).sum() * 0.9
    # Dust pixels (alpha 1..10) must be zeroed out
    dust = ((alpha >= 1) & (alpha <= 10)).sum()
    assert dust == 0

    out_path = tmp_path / "cutout_out.png"
    res = process_image(sample_small_rgba_png, out_path, engine_mode="smart_ai")
    assert res["format"] == "png"
    assert res["has_alpha"] is True
    with Image.open(res["output_path"]) as im:
        assert im.mode == "RGBA"
        a = np.asarray(im.getchannel("A"))
        near_opaque = (a >= 241).sum()
        solid_ratio = ((a == 255).sum() / max(1, near_opaque)) * 100
        dust_pct = (((a >= 1) & (a <= 10)).sum() / a.size) * 100
        assert solid_ratio >= 50.0
        assert dust_pct <= 1.0
