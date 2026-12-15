#!/usr/bin/env python3
"""Download and verify macOS upscayl-bin (NCNN/Vulkan) and default 4x models."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT_DIR / "bin"
MODELS_DIR = ROOT_DIR / "models"

UPSCAYL_RELEASE_API = "https://api.github.com/repos/upscayl/upscayl-ncnn/releases/latest"
FALLBACK_MACOS_ZIP_URL = (
    "https://github.com/upscayl/upscayl-ncnn/releases/download/20251207-174704/"
    "upscayl-bin-20251207-174704-macos.zip"
)
MODEL_RAW_BASE = "https://raw.githubusercontent.com/upscayl/upscayl/main/resources/models"
DEFAULT_MODELS = [
    "upscayl-standard-4x",
    "ultrasharp-4x",
    "remacri-4x",
    "digital-art-4x",
]


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "StockStudio-Setup/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)


def resolve_macos_zip_url() -> str:
    """Query GitHub releases/latest for macOS upscayl-bin zip, with fallback URL."""
    try:
        req = urllib.request.Request(
            UPSCAYL_RELEASE_API,
            headers={"User-Agent": "StockStudio-Setup/1.0", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for asset in data.get("assets", []):
            name = asset.get("name", "").lower()
            if "macos" in name and name.endswith(".zip"):
                return asset["browser_download_url"]
    except (urllib.error.URLError, json.JSONDecodeError, KeyError, TimeoutError):
        pass
    return FALLBACK_MACOS_ZIP_URL


def install_binary(force: bool = False) -> Path:
    """Download and install macOS upscayl-bin executable into bin/."""
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    target = BIN_DIR / "upscayl-bin"
    if target.exists() and not force:
        return target

    url = resolve_macos_zip_url()
    print(f"Downloading upscayl-bin from {url} ...")
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "upscayl-macos.zip"
        _download(url, zip_path)
        extract_dir = Path(tmp) / "extracted"
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

        found_bin = None
        for p in extract_dir.rglob("*"):
            if p.is_file() and p.name == "upscayl-bin":
                found_bin = p
                break
        if not found_bin:
            raise FileNotFoundError("upscayl-bin executable not found inside downloaded archive")

        shutil.copy2(found_bin, target)
        mode = target.stat().st_mode
        target.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        # Remove macOS quarantine flag if present
        subprocess.run(
            ["xattr", "-d", "com.apple.quarantine", str(target)],
            capture_output=True,
        )

        # Copy any bundled .bin/.param models if included in zip
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        for mf in extract_dir.rglob("*"):
            if mf.is_file() and mf.suffix in {".bin", ".param"}:
                dest_m = MODELS_DIR / mf.name
                if force or not dest_m.exists():
                    shutil.copy2(mf, dest_m)

    return target


def install_models(models: list[str] | None = None, force: bool = False) -> list[str]:
    """Ensure required NCNN .param and .bin model pairs exist in models/."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_models = models or DEFAULT_MODELS
    installed: list[str] = []

    for model_name in target_models:
        for ext in (".param", ".bin"):
            dest = MODELS_DIR / f"{model_name}{ext}"
            if dest.exists() and dest.stat().st_size > 0 and not force:
                continue
            url = f"{MODEL_RAW_BASE}/{model_name}{ext}"
            print(f"Downloading {model_name}{ext} ...")
            _download(url, dest)
        installed.append(model_name)
    return installed


def main() -> int:
    parser = argparse.ArgumentParser(description="Bootstrap upscayl-bin & NCNN models for macOS.")
    parser.add_argument("--force", action="store_true", help="Re-download binary and models")
    parser.add_argument("--models", nargs="*", help="Subset of models to install")
    args = parser.parse_args()

    binary = install_binary(force=args.force)
    models = install_models(models=args.models, force=args.force)
    print(f"Ready: {binary} | Models: {', '.join(models)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
