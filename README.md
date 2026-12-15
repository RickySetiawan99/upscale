# Stock Studio (`upscayl`)

Unified local app & CLI to prepare **JPG**, **transparent PNG**, **Vector EPS**, and **MP4/MOV motion video** assets for **Adobe Stock** & **Vecteezy** with built-in **Quality Gate**, **Similarity Gate (SQLite Portfolio Archive)**, and **Zero-API-Key Metadata Generation**.

## Key Capabilities

- **AI Upscaling (`upscayl-bin` NCNN Metal)**: Runs `upscayl-standard-4x`, `ultrasharp-4x`, `remacri-4x`, and `digital-art-4x` on Apple Silicon GPU.
- **Smart Policy (Anti-Rejection)**:
  - Images already `≥ 4 MP` are preserved cleanly (`sRGB` ICC embedded, zero blind 2× Lanczos blurring).
  - Transparent PNGs pass through a safe **Alpha Matte Cleaner** (locks solid interiors `≥ 250 → 255`, removes residual dust `≤ 10 → 0`).
  - Videos `≥ 1080p` optimize cleanly via `ffmpeg` to **20 Mbps CBR H.264 High L4.2 `bt709` CFR** without forced 4K up-conversion; opt-in AI frame upscaling is available for `< 1080p`.
- **Quality Gate**: Checks MP (4–100 MP), file size, `sRGB` ICC, PNG alpha solidity (`≥ 50%`) & dust (`≤ 1%`), Laplacian sharpness, exposure clipping, video codec/FPS/CFR/duration, and `Filename ≤ 30 chars`.
- **Similarity Gate & Persistent Archive (`data/portfolio.db`)**: Perceptual hashing (`pHash` + `dHash`, optional CLIP Tier-2) clusters near-duplicates inside each batch and flags matches against previously uploaded folders stored in SQLite.
- **Zero-API-Key Metadata Engine**:
  - Works out of the box using **Offline Local Analyzer** (filename/folder NLP + color/mood/composition/media traits + Adobe 21 categories + strict anti-AI/brand sanitizer).
  - Auto-upgrades to local **Ollama Vision** (`qwen2.5vl:3b`) when Ollama is running — still zero API keys!
  - Includes **Copy Prompt / Paste JSON** workflow plus optional `.env` OpenAI-compatible or Gemini API support.

## Setup

```bash
# 1. Install dependencies
uv sync --python 3.12 --extra dev

# 2. Download macOS upscayl-bin + NCNN models
uv run stock-studio setup-engine

# 3. (Optional, zero API key) Install local Ollama Vision on Apple Silicon
bash scripts/setup_local_vision.sh

# 4. (Optional) Override default settings (port, metadata provider, TTL, API keys)
cp .env.example .env
```

## Running the Project

### 1. Web UI (Recommended)

Start the local web server (default: `http://127.0.0.1:8105`):

```bash
uv run stock-studio serve
```

Or run directly using the existing virtualenv / Flask entrypoint:

```bash
.venv/bin/stock-studio serve
# or
.venv/bin/python app.py
```

Custom host/port:

```bash
uv run stock-studio serve --host 127.0.0.1 --port 8105
```

- Processed Web UI batches are stored temporarily in `storage/<batch_id>/out/` (with CSVs in `storage/<batch_id>/`) and are automatically deleted after **10 minutes** (`BATCH_TTL_MINUTES=10`). Download assets or the export ZIP from the UI before expiry.

### 2. CLI Batch Processing

Process a folder of raw assets directly into permanent `approved/` and `rejected/` output directories:

```bash
uv run stock-studio process /path/to/raw_assets --out /path/to/export
```

Common CLI options:
- `--engine smart_ai` (`smart_ai`, `force_ai`, `classic`, `optimize_only`)
- `--model upscayl-standard-4x` (`upscayl-standard-4x`, `ultrasharp-4x`, `remacri-4x`, `digital-art-4x`)
- `--provider auto` (`auto`, `offline`, `ollama`, `openai_compat`, `gemini`)
- `--eps` (also generate vector `.eps` / `.svg` files)
- `--upscale-video` (upscale videos below 1080p)
- `--no-vecteezy` (skip `Vecteezy_Metadata.csv` generation)

### 3. Index Existing Portfolio Archive (Optional)

Index previously uploaded batches into `data/portfolio.db` for duplicate detection:

```bash
uv run stock-studio import-archive /Users/ricky/Documents/project/latihan/genMotion/results/adobe-stock --label existing-uploads
```

### 4. Run Tests

```bash
uv run pytest -v
# or
.venv/bin/pytest -v
```

## Optional Extras

- **EPS Vector Conversion**: `vtracer` is installed by default (falls back to `.svg` if system `libcairo` is missing; install `brew install cairo && uv sync --extra vector` for native `.eps` output via `cairosvg`).
- **CLIP Tier-2 Semantic Similarity**: `uv sync --extra clip` and set `ENABLE_CLIP=true` in `.env`.
