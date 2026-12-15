"""Pluggable Metadata Orchestrator: Zero-API-Key Auto (Ollama -> Offline) + optional .env API + Manual Chat JSON."""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from src.config import get_settings
from src.metadata.local_offline import generate_offline_metadata
from src.metadata.sanitizer import sanitize_asset_metadata
from src.metadata.taxonomy import ADOBE_CATEGORIES

_VISION_HINTS = ("vl", "vision", "llava", "minicpm-v", "gemma3", "moondream", "bakllava")

SYSTEM_PROMPT = (
    "You are an Adobe Stock & Vecteezy SEO metadata expert. Return ONLY valid JSON with keys: "
    "title_adobe (English, descriptive, NO commas, max 70 chars), "
    "title_vecteezy (English, max 90 chars), "
    "description (1-2 clean commercial English sentences), "
    "category_adobe_id (string 1-21 from official Adobe Stock categories), "
    "keywords (array of 22-32 specific lowercase English keywords ordered most relevant first). "
    "Anti-spam rules: describe the exact visible subject, action, setting, and mood uniquely; "
    "NEVER reuse uniform formulaic title suffixes/prefixes across items (e.g. avoid repeating "
    "'... in Paper Cut Style', '... Illustration', or '... Background'); "
    "avoid generic filler keyword tails; "
    "NEVER include words like generative AI, AI generated, Midjourney, DALL-E, Firefly, Adobe, Shutterstock, or brand names."
)


def _build_vision_user_prompt(
    media_note: str,
    filename: str,
    avoid_title_phrases: list[str] | None = None,
    *,
    include_categories: bool = True,
) -> str:
    parts = [f"Analyze this {media_note} (filename hint: {filename})."]
    if avoid_title_phrases:
        recent = ", ".join(f'"{p}"' for p in avoid_title_phrases[-8:])
        parts.append(
            f"Do NOT reuse these title patterns/phrases already used in this batch: {recent}."
        )
    if include_categories:
        parts.append(f"Valid Adobe categories: {json.dumps(ADOBE_CATEGORIES)}.")
    parts.append("Return strict JSON only.")
    return " ".join(parts)


def _encode_visual_b64(visual_path: Path, max_dim: int = 512) -> str:
    with Image.open(visual_path) as im:
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.getchannel("A"))
            rgb = bg
        else:
            rgb = im.convert("RGB")
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_object(raw_text: str) -> dict | None:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def detect_ollama_status(ollama_url: str | None = None) -> dict:
    """Probe local Ollama daemon and identify installed vision-capable models."""
    base = (ollama_url or get_settings().ollama_url).rstrip("/")
    try:
        req = urllib.request.Request(f"{base}/api/tags", headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        all_models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        vision_models = [m for m in all_models if any(h in m.lower() for h in _VISION_HINTS)]
        return {
            "running": True,
            "all_models": all_models,
            "vision_models": vision_models,
            "default_vision_model": vision_models[0] if vision_models else None,
        }
    except Exception:
        return {"running": False, "all_models": [], "vision_models": [], "default_vision_model": None}


def _call_ollama_vision(
    visual_path: Path,
    filename: str,
    *,
    is_video: bool,
    has_alpha: bool,
    ollama_url: str,
    model_name: str,
    avoid_title_phrases: list[str] | None = None,
) -> dict | None:
    img_b64 = _encode_visual_b64(visual_path)
    media_note = (
        "3-frame contact sheet from a horizontal motion video asset"
        if is_video
        else ("transparent PNG cutout illustration" if has_alpha else "commercial stock image")
    )
    user_prompt = _build_vision_user_prompt(
        media_note,
        filename,
        avoid_title_phrases=avoid_title_phrases,
        include_categories=True,
    )
    payload = {
        "model": model_name,
        "stream": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt, "images": [img_b64]},
        ],
    }
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    content = (res.get("message") or {}).get("content", "")
    parsed = _extract_json_object(content)
    if parsed:
        parsed["source"] = f"ollama:{model_name}"
    return parsed


def _call_openai_compat_vision(
    visual_path: Path,
    filename: str,
    *,
    is_video: bool,
    has_alpha: bool,
    base_url: str,
    api_key: str,
    model_name: str,
    avoid_title_phrases: list[str] | None = None,
) -> dict | None:
    if not base_url or not api_key:
        return None
    img_b64 = _encode_visual_b64(visual_path)
    media_note = "3-frame video contact sheet" if is_video else ("transparent PNG cutout" if has_alpha else "stock image")
    user_prompt = _build_vision_user_prompt(
        media_note,
        filename,
        avoid_title_phrases=avoid_title_phrases,
        include_categories=False,
    )
    payload = {
        "model": model_name or "gpt-4o-mini",
        "temperature": 0.2,
        "max_tokens": 700,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": user_prompt,
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            },
        ],
    }
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        if endpoint.endswith("/v1"):
            endpoint = f"{endpoint}/chat/completions"
        else:
            endpoint = f"{endpoint}/v1/chat/completions"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    content = res["choices"][0]["message"]["content"]
    parsed = _extract_json_object(content)
    if parsed:
        parsed["source"] = f"openai_compat:{model_name or 'custom'}"
    return parsed


def _call_gemini_vision(
    visual_path: Path,
    filename: str,
    *,
    is_video: bool,
    has_alpha: bool,
    api_key: str,
    model_name: str,
    avoid_title_phrases: list[str] | None = None,
) -> dict | None:
    if not api_key:
        return None
    img_b64 = _encode_visual_b64(visual_path)
    media_note = "3-frame video contact sheet" if is_video else ("transparent PNG cutout" if has_alpha else "stock image")
    user_prompt = _build_vision_user_prompt(
        media_note,
        filename,
        avoid_title_phrases=avoid_title_phrases,
        include_categories=False,
    )
    prompt = f"{SYSTEM_PROMPT}\n\n{user_prompt}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                ]
            }
        ],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    text = res["candidates"][0]["content"]["parts"][0]["text"]
    parsed = _extract_json_object(text)
    if parsed:
        parsed["source"] = f"gemini:{model_name}"
    return parsed


def generate_asset_metadata(
    visual_path: Path,
    target_filename: str,
    orig_filename: str,
    *,
    provider: str | None = None,
    is_video: bool = False,
    has_alpha: bool = False,
    has_eps: bool = False,
    avoid_title_phrases: list[str] | None = None,
) -> dict:
    """Generate and strictly sanitize metadata using configured zero-key or optional API provider."""
    settings = get_settings()
    chosen_provider = (provider or settings.metadata_provider or "auto").lower()
    raw: dict | None = None

    if chosen_provider in ("auto", "ollama"):
        ollama_info = detect_ollama_status(settings.ollama_url)
        if ollama_info["running"]:
            model_to_use = (
                settings.ollama_vision_model
                if settings.ollama_vision_model in ollama_info["all_models"]
                else ollama_info["default_vision_model"]
            )
            if model_to_use:
                try:
                    raw = _call_ollama_vision(
                        visual_path,
                        orig_filename,
                        is_video=is_video,
                        has_alpha=has_alpha,
                        ollama_url=settings.ollama_url,
                        model_name=model_to_use,
                        avoid_title_phrases=avoid_title_phrases,
                    )
                except Exception:
                    raw = None

    elif chosen_provider == "openai_compat":
        try:
            raw = _call_openai_compat_vision(
                visual_path,
                orig_filename,
                is_video=is_video,
                has_alpha=has_alpha,
                base_url=settings.openai_compat_url,
                api_key=settings.openai_compat_api_key,
                model_name=settings.openai_compat_model,
                avoid_title_phrases=avoid_title_phrases,
            )
        except Exception:
            raw = None

    elif chosen_provider == "gemini":
        try:
            raw = _call_gemini_vision(
                visual_path,
                orig_filename,
                is_video=is_video,
                has_alpha=has_alpha,
                api_key=settings.gemini_api_key,
                model_name=settings.gemini_model,
                avoid_title_phrases=avoid_title_phrases,
            )
        except Exception:
            raw = None

    if raw is None:
        raw = generate_offline_metadata(
            visual_path,
            orig_filename,
            is_video=is_video,
            has_alpha=has_alpha,
            has_eps=has_eps,
        )

    return sanitize_asset_metadata(raw, filename=target_filename, is_vector_eps=has_eps)


def build_manual_chat_prompt(items: list[dict]) -> str:
    """Build a copy-paste prompt for free external AI chat enrichment (zero API key workflow)."""
    rows = [
        {
            "filename": it["filename"],
            "media_type": it.get("media_type", "image"),
            "current_title": (it.get("metadata") or {}).get("title_adobe", ""),
            "orig_hint": it.get("orig_filename", it["filename"]),
        }
        for it in items
    ]
    return (
        "Generate Adobe Stock & Vecteezy commercial English metadata for these files.\n"
        "Rules:\n"
        "1. Return ONLY a JSON array matching the exact `filename` values below.\n"
        "2. Each object keys: `filename`, `title_adobe` (no commas, <=70 chars), `title_vecteezy`, "
        "`description`, `category_adobe_id` (1-21), `keywords` (array of 22-32 specific lowercase keywords ordered most relevant first).\n"
        "3. Anti-spam & diversity: write a distinct `title_adobe` sentence structure for each asset; "
        "NEVER reuse identical style suffixes/prefixes (like '... in Paper Cut Style' or '... Background') across multiple files, "
        "and avoid copying the same generic keyword tail.\n"
        "4. NO words like generative AI, AI generated, Midjourney, Adobe, stock, or brand names.\n"
        f"5. Categories map: {json.dumps(ADOBE_CATEGORIES)}\n\n"
        f"Assets:\n{json.dumps(rows, indent=2)}"
    )


def parse_manual_json_import(raw_json: str) -> dict[str, dict]:
    """Parse pasted JSON array or object keyed by filename into a lookup dict."""
    text = raw_json.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    data = json.loads(text)
    mapping: dict[str, dict] = {}
    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict) and entry.get("filename"):
                entry["source"] = "manual_json_import"
                mapping[str(entry["filename"]).strip()] = entry
    elif isinstance(data, dict):
        if "filename" in data:
            data["source"] = "manual_json_import"
            mapping[str(data["filename"]).strip()] = data
        else:
            for k, v in data.items():
                if isinstance(v, dict):
                    v["source"] = "manual_json_import"
                    mapping[str(k).strip()] = v
    else:
        raise ValueError("Expected JSON array or object keyed by filename")
    return mapping
