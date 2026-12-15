"""Smart Adobe Stock image pipeline: NCNN AI upscale, sRGB ICC, safe PNG alpha matte cleaner."""

from __future__ import annotations

import io
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageEnhance, ImageFilter, ImageOps

from src.config import ADOBE_MAX_IMAGE_BYTES, ADOBE_MAX_PIXELS, ADOBE_MIN_PIXELS
from src.engines import upscayl_ncnn

SRGB_PROFILE = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
SRGB_ICC_BYTES = SRGB_PROFILE.tobytes()

DENOISE_KERNELS = {"none": 0, "low": 3, "medium": 3, "strong": 5}
SHARPEN_PARAMS = {
    "none": (0.0, 0, 0),
    "low": (1.2, 60, 4),
    "medium": (1.5, 95, 3),
    "strong": (1.8, 130, 2),
}


def image_has_transparency(img: Image.Image) -> bool:
    """Return True if the image actually contains non-opaque pixels."""
    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
        return bool((alpha < 255).any())
    return False


def ensure_srgb(img: Image.Image, target_mode: str | None = None) -> Image.Image:
    """Convert non-sRGB ICC profile to canonical sRGB cleanly, preserving alpha when RGBA."""
    mode = target_mode or ("RGBA" if img.mode == "RGBA" else "RGB")
    icc = img.info.get("icc_profile")
    working = img.convert(mode)
    if not icc:
        return working

    try:
        src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        desc = ImageCms.getProfileDescription(src_profile).strip().lower()
        if "srgb" in desc:
            return working
        if mode == "RGBA":
            rgb_part = working.convert("RGB")
            alpha_part = working.getchannel("A")
            converted_rgb = ImageCms.profileToProfile(rgb_part, src_profile, SRGB_PROFILE, outputMode="RGB")
            converted_rgb.putalpha(alpha_part)
            return converted_rgb
        return ImageCms.profileToProfile(working, src_profile, SRGB_PROFILE, outputMode="RGB")
    except Exception:
        return working


def clean_png_alpha(img: Image.Image, edge_smooth: str = "medium") -> Image.Image:
    """Clean alpha matte safely: lock solid interior (250..255 -> 255) & drop dust (1..10 -> 0).

    Unlike naive full-alpha Gaussian blur, this preserves solid interiors and avoids halos.
    """
    rgba = img.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    alpha = arr[:, :, 3]

    # Lock solid foreground interior so Adobe Stock alpha solidity (>= 50% @ 255) never degrades
    alpha[alpha >= 250] = 255
    # Remove faint residual alpha dust that triggers dirty-matte warnings
    alpha[alpha <= 10] = 0

    # Zero hidden RGB color underneath fully transparent pixels to prevent fringe halos
    transparent_mask = alpha == 0
    arr[transparent_mask, :3] = 0

    if edge_smooth in ("low", "medium", "strong"):
        radius = {"low": 0.6, "medium": 0.9, "strong": 1.2}[edge_smooth]
        alpha_img = Image.fromarray(alpha, mode="L")
        blurred = np.asarray(alpha_img.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.uint8)
        # Apply smoothing strictly on semi-transparent boundary pixels only
        edge_band = (alpha > 10) & (alpha < 250)
        alpha[edge_band] = blurred[edge_band]
        alpha[alpha <= 10] = 0
        arr[alpha == 0, :3] = 0

    arr[:, :, 3] = alpha
    return Image.fromarray(arr, mode="RGBA")


def _classic_enhance_rgb(rgb: Image.Image, denoise_level: str, sharpen_level: str, is_cutout: bool) -> Image.Image:
    """Controlled classic chroma denoise + unsharp detail recovery."""
    out = rgb
    kernel = DENOISE_KERNELS.get(denoise_level, 0)
    if kernel >= 3:
        ycbcr = out.convert("YCbCr")
        y, cb, cr = ycbcr.split()
        cb = cb.filter(ImageFilter.MedianFilter(size=kernel))
        cr = cr.filter(ImageFilter.MedianFilter(size=kernel))
        out = Image.merge("YCbCr", (y, cb, cr)).convert("RGB")

    radius, percent, threshold = SHARPEN_PARAMS.get(sharpen_level, (0.0, 0, 0))
    if radius > 0 and percent > 0:
        if is_cutout:
            percent = int(percent * 0.7)
        out = out.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))
    return out


def _compute_target_dimensions(w: int, h: int, scale: float, max_mp: float) -> tuple[int, int]:
    """Compute scaled dimensions clamped safely within Adobe Stock 4..100 MP and max_mp."""
    cap_pixels = min(int(max_mp * 1_000_000), ADOBE_MAX_PIXELS)
    target_w = max(1, int(round(w * scale)))
    target_h = max(1, int(round(h * scale)))
    total = target_w * target_h
    if total > cap_pixels:
        ratio = math.sqrt(cap_pixels / float(total))
        target_w = max(1, int(target_w * ratio))
        target_h = max(1, int(target_h * ratio))
    if target_w * target_h < ADOBE_MIN_PIXELS:
        ratio = math.sqrt((ADOBE_MIN_PIXELS * 1.05) / float(max(1, target_w * target_h)))
        target_w = max(1, int(math.ceil(target_w * ratio)))
        target_h = max(1, int(math.ceil(target_h * ratio)))
    return target_w, target_h


def _upscale_via_ncnn(img: Image.Image, model: str, ncnn_scale: int = 4) -> Image.Image:
    """Run upscayl-bin on an RGBA or RGB image. Preserves alpha cleanly if NCNN drops/hazes it."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        in_path = tmp_dir / "in.png"
        out_path = tmp_dir / "out.png"
        has_alpha = img.mode == "RGBA"

        img.save(in_path, format="PNG")
        upscayl_ncnn.upscale_file(in_path, out_path, model=model, scale=ncnn_scale, fmt="png")
        with Image.open(out_path) as upscaled_raw:
            upscaled = upscaled_raw.copy()

        # Verify alpha channel preservation: if original had alpha and output dropped it, upscale alpha separately
        if has_alpha and upscaled.mode != "RGBA":
            alpha_in = img.getchannel("A").convert("RGB")
            alpha_in_path = tmp_dir / "alpha_in.png"
            alpha_out_path = tmp_dir / "alpha_out.png"
            alpha_in.save(alpha_in_path, format="PNG")
            upscayl_ncnn.upscale_file(alpha_in_path, alpha_out_path, model=model, scale=ncnn_scale, fmt="png")
            with Image.open(alpha_out_path) as up_alpha_raw:
                up_alpha = up_alpha_raw.convert("L").resize(upscaled.size, Image.Resampling.LANCZOS)
            upscaled = upscaled.convert("RGBA")
            upscaled.putalpha(up_alpha)
        return upscaled


def _save_image_compliant(img: Image.Image, output_path: Path, output_format: str) -> Path:
    """Save JPG or PNG with embedded sRGB ICC profile and <= 45 MB compliance."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = output_format.lower().lstrip(".")

    if fmt in ("jpg", "jpeg"):
        final_path = output_path.with_suffix(".jpg")
        if img.mode == "RGBA":
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.getchannel("A"))
            rgb = bg
        else:
            rgb = img.convert("RGB")

        for quality, subsampling in ((98, 0), (95, 0), (92, 1), (88, 2)):
            rgb.save(
                final_path,
                format="JPEG",
                quality=quality,
                subsampling=subsampling,
                optimize=True,
                dpi=(300, 300),
                icc_profile=SRGB_ICC_BYTES,
            )
            if final_path.stat().st_size <= ADOBE_MAX_IMAGE_BYTES:
                break
        return final_path

    final_path = output_path.with_suffix(".png")
    img.save(
        final_path,
        format="PNG",
        compress_level=6,
        optimize=True,
        dpi=(300, 300),
        icc_profile=SRGB_ICC_BYTES,
    )
    return final_path


def process_image(
    input_path: Path,
    output_path: Path,
    *,
    engine_mode: str = "smart_ai",
    ncnn_model: str = upscayl_ncnn.DEFAULT_PHOTO_MODEL,
    scale: float = 2.0,
    max_mp: float = 24.0,
    output_format: str = "auto",
    clean_alpha: bool = True,
    edge_smooth: str = "medium",
    denoise_level: str = "low",
    sharpen_level: str = "low",
) -> dict:
    """Process one image with Smart Adobe Stock policy and return detailed telemetry."""
    with Image.open(input_path) as raw:
        raw_fixed = ImageOps.exif_transpose(raw)
        orig_w, orig_h = raw_fixed.size
        orig_pixels = orig_w * orig_h
        has_alpha = image_has_transparency(raw_fixed)
        working = ensure_srgb(raw_fixed, target_mode="RGBA" if has_alpha else "RGB")

    # Resolve auto output format
    chosen_fmt = output_format.lower().lstrip(".")
    if chosen_fmt == "auto":
        chosen_fmt = "png" if has_alpha else "jpg"

    ai_ready = upscayl_ncnn.is_available()
    should_upscale = False
    use_ai = False
    warnings: list[str] = []

    if engine_mode == "optimize_only":
        should_upscale = orig_pixels < ADOBE_MIN_PIXELS
        use_ai = False
        if should_upscale and ai_ready:
            use_ai = True
    elif engine_mode == "classic":
        should_upscale = orig_pixels < ADOBE_MIN_PIXELS or scale > 1.0
        use_ai = False
    elif engine_mode == "force_ai":
        should_upscale = True
        use_ai = ai_ready
        if not ai_ready:
            warnings.append("upscayl-bin unavailable; fell back to classic Lanczos")
    else:  # smart_ai (default)
        if orig_pixels < ADOBE_MIN_PIXELS:
            should_upscale = True
            use_ai = ai_ready
            if not ai_ready:
                warnings.append("upscayl-bin unavailable for <4MP image; used classic Lanczos fallback")
        else:
            # Smart Policy: >= 4 MP images stay at native sharp resolution (avoids softness rejection)
            should_upscale = False
            use_ai = False

    engine_used = "optimize_only"
    result_img = working

    if should_upscale:
        eff_scale = max(scale, math.sqrt((ADOBE_MIN_PIXELS * 1.1) / float(max(1, orig_pixels))))
        target_w, target_h = _compute_target_dimensions(orig_w, orig_h, eff_scale, max_mp)
        if use_ai:
            chosen_model = (
                upscayl_ncnn.DEFAULT_ILLUSTRATION_MODEL
                if has_alpha and ncnn_model == upscayl_ncnn.DEFAULT_PHOTO_MODEL
                else ncnn_model
            )
            ncnn_out = _upscale_via_ncnn(result_img, model=chosen_model, ncnn_scale=4)
            if ncnn_out.size != (target_w, target_h):
                result_img = ncnn_out.resize((target_w, target_h), Image.Resampling.LANCZOS)
            else:
                result_img = ncnn_out
            engine_used = f"upscayl:{chosen_model}"
        else:
            result_img = result_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
            engine_used = "classic:lanczos"
    else:
        # Clamp only if exceeds Adobe 100 MP limit
        if orig_pixels > ADOBE_MAX_PIXELS:
            target_w, target_h = _compute_target_dimensions(orig_w, orig_h, 1.0, max_mp=95.0)
            result_img = result_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
            engine_used = "downscale_to_limit"

    # Light enhancement only when explicitly classic or requested on low-res upscale
    if not use_ai and (denoise_level != "none" or sharpen_level != "none"):
        if should_upscale or engine_mode == "classic":
            if result_img.mode == "RGBA":
                alpha_keep = result_img.getchannel("A")
                rgb_clean = _classic_enhance_rgb(result_img.convert("RGB"), denoise_level, sharpen_level, is_cutout=True)
                rgb_clean.putalpha(alpha_keep)
                result_img = rgb_clean
            else:
                result_img = _classic_enhance_rgb(result_img.convert("RGB"), denoise_level, sharpen_level, is_cutout=False)

    # Clean PNG alpha matte safely if transparent
    if has_alpha and clean_alpha:
        result_img = clean_png_alpha(result_img, edge_smooth=edge_smooth)

    # Finalize target mode before save
    if chosen_fmt in ("jpg", "jpeg") and result_img.mode != "RGBA":
        result_img = result_img.convert("RGB")
    elif chosen_fmt == "png" and not has_alpha:
        warnings.append("Opaque PNG exported without transparency; Adobe Stock recommends JPG for non-transparent images")

    final_path = _save_image_compliant(result_img, output_path, chosen_fmt)
    final_w, final_h = result_img.size

    return {
        "media_type": "image",
        "output_path": str(final_path),
        "filename": final_path.name,
        "format": final_path.suffix.lstrip(".").lower(),
        "orig_w": orig_w,
        "orig_h": orig_h,
        "final_w": final_w,
        "final_h": final_h,
        "orig_mp": round(orig_pixels / 1_000_000, 2),
        "final_mp": round((final_w * final_h) / 1_000_000, 2),
        "upscaled": should_upscale,
        "engine_used": engine_used,
        "has_alpha": has_alpha,
        "size_bytes": final_path.stat().st_size,
        "warnings": warnings,
    }
