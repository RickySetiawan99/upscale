"""Tests for upscayl-bin Apple Silicon NCNN engine wrapper."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from src.engines import upscayl_ncnn


def test_upscayl_binary_and_models_ready():
    assert upscayl_ncnn.is_available(), "Expected upscayl-bin and models installed via setup_upscayl_bin.py"
    models = upscayl_ncnn.list_models()
    assert "upscayl-standard-4x" in models
    assert "ultrasharp-4x" in models


def test_upscayl_bin_rgb_4x_metal(sample_small_rgb_png: Path, tmp_path: Path):
    out_path = tmp_path / "upscaled_rgb.png"
    res = upscayl_ncnn.upscale_file(
        sample_small_rgb_png,
        out_path,
        model="upscayl-standard-4x",
        scale=4,
    )
    assert out_path.exists()
    assert res["model"] == "upscayl-standard-4x"
    with Image.open(out_path) as im:
        assert im.size == (1024, 1024)


def test_upscayl_bin_rgba_alpha_behavior(sample_small_rgba_png: Path, tmp_path: Path):
    out_path = tmp_path / "upscaled_rgba.png"
    upscayl_ncnn.upscale_file(
        sample_small_rgba_png,
        out_path,
        model="ultrasharp-4x",
        scale=4,
    )
    assert out_path.exists()
    with Image.open(out_path) as im:
        assert im.size == (1024, 1024)
        assert im.mode == "RGBA"
