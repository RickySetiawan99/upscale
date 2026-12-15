"""Zero-API-Key offline visual & filename metadata analyzer (always works locally)."""

from __future__ import annotations

import re
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from src.metadata.taxonomy import ADOBE_CATEGORIES, TOPIC_RULES

_STOPWORDS = {
    "img", "dsc", "pic", "photo", "image", "video", "clip", "frame", "asset",
    "upscaled", "enhanced", "optimized", "final", "copy", "edit", "v1", "v2", "v3",
    "adobe", "stock", "png", "jpg", "jpeg", "mp4", "mov", "webp", "render", "export",
}

_COLOR_LABELS = [
    ("warm gold", (22, 60)),
    ("orange glow", (8, 22)),
    ("crimson red", (0, 8)),
    ("deep red", (340, 360)),
    ("magenta pink", (290, 340)),
    ("royal purple", (255, 290)),
    ("deep blue", (200, 255)),
    ("cyan teal", (165, 200)),
    ("emerald green", (95, 165)),
    ("fresh lime", (60, 95)),
]


def _tokenize_name(path: Path) -> list[str]:
    """Extract meaningful words from filename and immediate non-generic parent folder."""
    candidates = [path.stem]
    parent_name = path.parent.name.lower()
    if parent_name not in {"in", "out", "approved", "orig", "raw", "storage", "uploads", "adobe-stock", "tmp"}:
        candidates.insert(0, path.parent.name)

    tokens: list[str] = []
    seen = set()
    for raw in candidates:
        # Strip leading sequence numbers like 01- or 18-
        cleaned = re.sub(r"^\d+[-_]+", "", raw)
        # Split camelCase then punctuation
        cleaned = re.sub(r"([a-z])([A-Z])", r"\1 \2", cleaned)
        parts = re.split(r"[^a-zA-Z0-9]+", cleaned.lower())
        for p in parts:
            if not p or p.isdigit() or len(p) <= 1 or p in _STOPWORDS:
                continue
            if p not in seen:
                seen.add(p)
                tokens.append(p)
    return tokens


def _rgb_to_hue_name(r: float, g: float, b: float) -> str:
    """Classify mean foreground RGB into commercial color phrasing."""
    mx = max(r, g, b)
    mn = min(r, g, b)
    v = mx / 255.0
    s = 0.0 if mx == 0 else (mx - mn) / mx
    if v < 0.22:
        return "dark moody"
    if s < 0.14:
        return "minimalist white" if v > 0.78 else "neutral gray"

    if mx == mn:
        hue = 0.0
    elif mx == r:
        hue = (60 * ((g - b) / (mx - mn))) % 360
    elif mx == g:
        hue = 60 * ((b - r) / (mx - mn)) + 120
    else:
        hue = 60 * ((r - g) / (mx - mn)) + 240

    for label, (lo, hi) in _COLOR_LABELS:
        if lo <= hue <= hi:
            return label
    return "vibrant color"


def _analyze_visual_traits(image_path: Path, is_video: bool, has_alpha: bool) -> dict:
    """Compute dominant color mood, orientation, contrast, and isolation traits via numpy."""
    with Image.open(image_path) as im:
        thumb = im.copy()
        thumb.thumbnail((160, 160), Image.Resampling.LANCZOS)
        w, h = im.size

        if thumb.mode == "RGBA":
            arr = np.asarray(thumb, dtype=np.uint8)
            mask = arr[:, :, 3] > 32
            rgb_pixels = arr[:, :, :3][mask] if mask.any() else arr[:, :, :3].reshape(-1, 3)
        else:
            rgb_pixels = np.asarray(thumb.convert("RGB"), dtype=np.uint8).reshape(-1, 3)

    mean_rgb = rgb_pixels.mean(axis=0)
    luma = 0.299 * rgb_pixels[:, 0] + 0.587 * rgb_pixels[:, 1] + 0.114 * rgb_pixels[:, 2]
    mean_luma = float(luma.mean())
    std_luma = float(luma.std())

    color_phrase = _rgb_to_hue_name(float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2]))
    mood = "dark background" if mean_luma < 85 else ("bright airy" if mean_luma > 180 else "balanced lighting")
    contrast = "high contrast" if std_luma > 60 else "soft tone"

    if w > h * 1.15:
        aspect = "horizontal"
    elif h > w * 1.15:
        aspect = "vertical"
    else:
        aspect = "square"

    return {
        "color_phrase": color_phrase,
        "mood": mood,
        "contrast": contrast,
        "aspect": aspect,
        "is_video": is_video,
        "has_alpha": has_alpha,
    }


def _pick_variant_index(orig_filename: str, num_variants: int) -> int:
    """Deterministic CRC32 per-file selector so sequential batches vary phrasing evenly."""
    return zlib.crc32(orig_filename.encode("utf-8")) % max(1, num_variants)


def generate_offline_metadata(
    visual_path: Path,
    orig_filename: str,
    *,
    is_video: bool = False,
    has_alpha: bool = False,
    has_eps: bool = False,
) -> dict:
    """Generate clean commercial English Adobe Stock & Vecteezy metadata without any API key."""
    source_tokens = _tokenize_name(Path(orig_filename))
    parent_tokens = _tokenize_name(visual_path)
    all_tokens = list(dict.fromkeys(source_tokens + [t for t in parent_tokens if t not in source_tokens]))
    token_set = set(all_tokens)

    traits = _analyze_visual_traits(visual_path, is_video=is_video, has_alpha=has_alpha)

    # Infer best Adobe category & theme keywords from rules
    chosen_cat = "8" if (has_alpha or is_video or has_eps) else "8"
    theme_keywords: list[str] = []
    matched_rules = 0
    for rule_tokens, cat_id, kws in TOPIC_RULES:
        if token_set & rule_tokens:
            if matched_rules == 0:
                chosen_cat = cat_id
            theme_keywords.extend(kws)
            matched_rules += 1

    if not source_tokens:
        subject_phrase = (
            "Abstract Motion Scene"
            if is_video
            else ("Clean Cutout Element" if has_alpha else "Modern Visual Composition")
        )
    else:
        subject_words = [w.capitalize() for w in source_tokens[:6]]
        subject_phrase = " ".join(subject_words)

    color_word = traits["color_phrase"].title()
    mood_word = traits["mood"].title()
    aspect_word = traits["aspect"].title()
    v_idx = _pick_variant_index(orig_filename, 4)

    if is_video:
        title_patterns = [
            f"{subject_phrase} in {color_word} Motion",
            f"Dynamic {subject_phrase} {color_word} Footage",
            f"{color_word} {subject_phrase} Animated Sequence",
            f"{aspect_word} {subject_phrase} with {mood_word} Light",
        ]
        title_adobe = title_patterns[v_idx]
        description = (
            f"Smooth {traits['aspect']} motion video clip featuring {subject_phrase.lower()} "
            f"with {traits['color_phrase']} tones and {traits['mood']} lighting."
        )
    elif has_alpha:
        title_patterns = [
            f"{subject_phrase} Cutout on Clear Backdrop",
            f"Isolated {subject_phrase} in {color_word} Palette",
            f"Single {subject_phrase} Graphic Asset",
            f"{color_word} {subject_phrase} PNG Design Element",
        ]
        title_adobe = title_patterns[v_idx]
        description = (
            f"Clean cutout graphic element of {subject_phrase.lower()} in {traits['color_phrase']} palette, "
            f"isolated with transparent background for creative layouts."
        )
    elif has_eps:
        title_patterns = [
            f"{subject_phrase} {color_word} Graphic Artwork",
            f"Clean {subject_phrase} Design Concept",
            f"{color_word} {subject_phrase} Editorial Scene",
            f"Stylized {subject_phrase} in {color_word} Tones",
        ]
        title_adobe = title_patterns[v_idx]
        description = (
            f"Crisp graphic illustration depicting {subject_phrase.lower()} in {traits['color_phrase']} tones "
            f"with {traits['contrast']} styling."
        )
    else:
        title_patterns = [
            f"{subject_phrase} with {color_word} Tones",
            f"{aspect_word} {subject_phrase} Composition",
            f"{color_word} {subject_phrase} in {mood_word} Mood",
            f"Commercial {subject_phrase} {traits['contrast'].title()} View",
        ]
        title_adobe = title_patterns[v_idx]
        description = (
            f"Detailed {traits['aspect']} visual composition of {subject_phrase.lower()} featuring "
            f"{traits['color_phrase']} hues and {traits['mood']}."
        )

    # Build ordered non-spam specific keyword list (22-30 terms, rotated per asset to avoid identical tails)
    keywords: list[str] = []
    keywords.extend(source_tokens)
    keywords.extend(theme_keywords[:6])

    color_parts = [p.strip() for p in traits["color_phrase"].split() if len(p.strip()) > 2]
    keywords.extend(color_parts)
    keywords.extend([traits["aspect"], traits["mood"], traits["contrast"]])

    if is_video:
        mode_pool = [
            "motion background", "video footage", "seamless", "animation",
            "motion graphic", "visual effect", "cinematic", "widescreen", "clip",
        ]
    elif has_alpha:
        mode_pool = [
            "isolated", "transparent background", "cutout", "png element",
            "graphic element", "design element", "object", "overlay", "sticker",
        ]
    else:
        mode_pool = [
            "composition", "editorial", "commercial", "concept",
            "visual design", "layout", "scene", "minimalist", "creative",
        ]

    # Always keep primary mode anchor (e.g. 'isolated') then rotate remaining descriptors
    if mode_pool:
        keywords.append(mode_pool[0])
        tail = mode_pool[1:]
        rot = v_idx % max(1, len(tail))
        rotated_tail = tail[rot:] + tail[:rot]
        keywords.extend(rotated_tail[:5])

    # Top up to 29 unique descriptors using rotated general pool (close to 30 Adobe Stock sweet spot)
    keywords = list(dict.fromkeys(k.strip().lower() for k in keywords if k and k.strip()))
    general_pool = [
        "visual", "artistic", "clean", "sleek", "aesthetic", "atmospheric",
        "vibrant", "stylish", "contemporary", "studio", "lighting", "textured",
        "dynamic", "elegant", "bright", "smooth", "detail", "closeup",
        "vivid", "polished", "creative art", "modern artwork", "editorial visual",
    ]
    rot_gen = _pick_variant_index(orig_filename, len(general_pool))
    rotated_gen = general_pool[rot_gen:] + general_pool[:rot_gen]
    for term in rotated_gen:
        if len(keywords) >= 29:
            break
        if term not in keywords:
            keywords.append(term)

    return {
        "title_adobe": title_adobe,
        "title_vecteezy": f"{title_adobe} - Commercial Asset",
        "description": description,
        "category_adobe_id": chosen_cat,
        "category_name": ADOBE_CATEGORIES.get(chosen_cat, "Graphic Resources"),
        "keywords": keywords,
        "source": "offline_local",
    }
