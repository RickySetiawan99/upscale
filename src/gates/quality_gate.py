"""Deterministic Adobe Stock Quality Gate for images (JPG/PNG) and videos (MP4/MOV)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms

from src.config import (
    ADOBE_ALLOWED_VIDEO_CODECS,
    ADOBE_ALLOWED_VIDEO_FPS,
    ADOBE_MAX_IMAGE_BYTES,
    ADOBE_MAX_PIXELS,
    ADOBE_MAX_VIDEO_BYTES,
    ADOBE_MAX_VIDEO_DURATION,
    ADOBE_MIN_PIXELS,
    ADOBE_MIN_VIDEO_DURATION,
    get_settings,
)
from src.engines.video_pipeline import probe_video


def _laplacian_variance(rgb_or_l: np.ndarray) -> float:
    """Compute 3x3 discrete Laplacian variance on grayscale float32 image without OpenCV."""
    if rgb_or_l.ndim == 3:
        gray = (
            0.299 * rgb_or_l[:, :, 0].astype(np.float32)
            + 0.587 * rgb_or_l[:, :, 1].astype(np.float32)
            + 0.114 * rgb_or_l[:, :, 2].astype(np.float32)
        )
    else:
        gray = rgb_or_l.astype(np.float32)

    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0

    # Downsample huge images before Laplacian so metric stays consistent & fast
    max_side = max(gray.shape[:2])
    if max_side > 1600:
        step = max(1, max_side // 1200)
        gray = gray[::step, ::step]

    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def evaluate_image_quality(path: Path) -> dict:
    """Audit image against Adobe Stock compliance & perceptual quality metrics."""
    settings = get_settings()
    errors: list[str] = []
    warnings: list[str] = []
    metrics: dict = {}

    if len(path.name) > settings.adobe_max_filename_len:
        errors.append(f"Filename length {len(path.name)} > {settings.adobe_max_filename_len} chars")

    size_bytes = path.stat().st_size
    metrics["size_bytes"] = size_bytes
    if size_bytes > ADOBE_MAX_IMAGE_BYTES:
        errors.append(f"File size {size_bytes / (1024 * 1024):.2f} MB > 45 MB limit")

    ext = path.suffix.lower()
    with Image.open(path) as im:
        w, h = im.size
        pixels = w * h
        mp = pixels / 1_000_000
        metrics.update({"width": w, "height": h, "megapixels": round(mp, 2), "mode": im.mode})

        if pixels < ADOBE_MIN_PIXELS or pixels > ADOBE_MAX_PIXELS:
            errors.append(f"Resolution {mp:.2f} MP outside Adobe Stock 4-100 MP")

        # Color profile check
        icc = im.info.get("icc_profile")
        if not icc:
            errors.append("Missing ICC color profile (expected sRGB)")
            metrics["icc_profile"] = None
        else:
            try:
                desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
            except Exception:
                desc = "invalid"
            metrics["icc_profile"] = desc
            if "srgb" not in desc.lower():
                errors.append(f"ICC profile '{desc}' is not sRGB")

        # Alpha checks for PNG vs RGB check for JPG
        alpha_arr = None
        if ext == ".png":
            if im.mode != "RGBA":
                errors.append(f"PNG mode is {im.mode}, expected RGBA with transparency")
            else:
                alpha_arr = np.asarray(im.getchannel("A"), dtype=np.uint8)
                hist = im.getchannel("A").histogram()
                tot = w * h
                if hist[0] == 0:
                    errors.append("PNG has no transparent pixels (alpha=0 count is 0)")
                near_opaque = sum(hist[241:256])
                if near_opaque == 0:
                    errors.append("PNG has no opaque foreground pixels")
                    solid_ratio = 0.0
                else:
                    solid_ratio = (hist[255] / near_opaque) * 100.0
                    if solid_ratio < 50.0:
                        errors.append(
                            f"PNG solid interior (alpha=255) is {solid_ratio:.1f}% (< 50% semi-transparent matte)"
                        )
                dust_pct = (sum(hist[1:11]) / tot) * 100.0
                if dust_pct > 1.0:
                    errors.append(f"PNG alpha background dust (alpha 1-10) is {dust_pct:.2f}% (> 1.0%)")
                metrics["alpha_solid_ratio_pct"] = round(solid_ratio, 1)
                metrics["alpha_dust_pct"] = round(dust_pct, 3)
        elif ext in (".jpg", ".jpeg"):
            if im.mode != "RGB":
                errors.append(f"JPEG mode is {im.mode}, expected RGB")
        else:
            errors.append(f"Unsupported Adobe Stock raster extension '{ext}' (use JPG or PNG)")

        # Perceptual sharpness & exposure clipping on visible pixels
        rgb_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        sharpness = _laplacian_variance(rgb_arr)
        metrics["sharpness_laplacian"] = round(sharpness, 2)

        if alpha_arr is not None:
            fg_mask = alpha_arr > 128
            fg_pixels = rgb_arr[fg_mask]
        else:
            fg_pixels = rgb_arr.reshape(-1, 3)

        if len(fg_pixels) > 0:
            clip_white = float((fg_pixels >= 254).all(axis=1).mean() * 100.0)
            clip_black = float((fg_pixels <= 1).all(axis=1).mean() * 100.0)
        else:
            clip_white = clip_black = 0.0
        metrics["clip_white_pct"] = round(clip_white, 1)
        metrics["clip_black_pct"] = round(clip_black, 1)

        if sharpness < 18.0:
            warnings.append(f"Low sharpness score ({sharpness:.1f} < 18) — image may appear soft at 100% zoom")
        elif sharpness > 8000.0:
            warnings.append(f"Very high edge variance ({sharpness:.0f}) — check for oversharpening halos or noise")

        if clip_white > 40.0:
            warnings.append(f"High pure-white highlight area ({clip_white:.1f}%) — verify not overexposed")
        if clip_black > 45.0:
            warnings.append(f"High crushed-black shadow area ({clip_black:.1f}%) — verify shadow detail")

    # Compute 0-100 quality score
    score = 100.0
    score -= len(errors) * 35.0
    score -= len(warnings) * 10.0
    if sharpness < 18.0:
        score -= 12.0
    elif sharpness >= 60.0:
        score += 3.0
    score = max(0.0, min(100.0, round(score, 1)))

    status = "FAIL" if errors else ("WARN" if warnings else "PASS")
    return {
        "media_type": "image",
        "status": status,
        "score": score,
        "errors": errors,
        "warnings": warnings,
        "metrics": metrics,
    }


def evaluate_video_quality(path: Path) -> dict:
    """Audit MP4/MOV video against Adobe Stock technical standards via ffprobe."""
    settings = get_settings()
    errors: list[str] = []
    warnings: list[str] = []

    if len(path.name) > settings.adobe_max_filename_len:
        errors.append(f"Filename length {len(path.name)} > {settings.adobe_max_filename_len} chars")

    size_bytes = path.stat().st_size
    if size_bytes > ADOBE_MAX_VIDEO_BYTES:
        errors.append(f"File size {size_bytes / (1024 * 1024):.1f} MB > 3900 MB limit")

    try:
        info = probe_video(path)
    except Exception as exc:
        return {
            "media_type": "video",
            "status": "FAIL",
            "score": 0.0,
            "errors": [str(exc)],
            "warnings": [],
            "metrics": {"size_bytes": size_bytes},
        }

    if info["codec"] not in ADOBE_ALLOWED_VIDEO_CODECS:
        errors.append(f"Codec '{info['codec']}' not allowed (expected H.264/ProRes)")

    w, h = info["width"], info["height"]
    if min(w, h) < 1080 or max(w, h) < 1920:
        errors.append(f"Resolution {w}x{h} below 1920x1080 / 1080x1920 minimum")

    dur = info["duration"]
    if dur < ADOBE_MIN_VIDEO_DURATION or dur > ADOBE_MAX_VIDEO_DURATION:
        errors.append(f"Duration {dur:.2f}s outside Adobe Stock {ADOBE_MIN_VIDEO_DURATION:.0f}-{ADOBE_MAX_VIDEO_DURATION:.0f}s")

    fps = info["r_fps"]
    if not any(abs(fps - allowed) <= 0.05 for allowed in ADOBE_ALLOWED_VIDEO_FPS):
        errors.append(f"Frame rate {fps:.3f} fps is not a standard Adobe Stock FPS")

    if info["is_vfr"]:
        errors.append(f"Variable frame rate detected (r_fps={info['r_fps']}, avg_fps={info['avg_fps']}) — CFR required")

    if info["bit_rate"] and info["bit_rate"] < 5_000_000:
        warnings.append(
            f"Low bitrate ({info['bitrate_mbps']:.2f} Mbps < 5 Mbps) — target 20 Mbps CBR for motion graphics"
        )

    if info["has_audio"]:
        warnings.append("Audio stream present — strip audio unless ambient sound is intentional")

    score = 100.0 - len(errors) * 35.0 - len(warnings) * 8.0
    if info["bitrate_mbps"] >= 18.0:
        score += 2.0
    score = max(0.0, min(100.0, round(score, 1)))
    status = "FAIL" if errors else ("WARN" if warnings else "PASS")

    return {
        "media_type": "video",
        "status": status,
        "score": score,
        "errors": errors,
        "warnings": warnings,
        "metrics": info,
    }


def evaluate_asset_quality(path: Path) -> dict:
    """Dispatch quality audit based on extension."""
    ext = path.suffix.lower()
    if ext in {".mp4", ".mov"}:
        return evaluate_video_quality(path)
    return evaluate_image_quality(path)
