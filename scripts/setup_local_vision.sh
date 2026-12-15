#!/usr/bin/env bash
set -euo pipefail

echo "=== Optional Local Vision Setup (Ollama — Zero API Key) ==="
if ! command -v ollama >/dev/null 2>&1; then
  echo "Installing Ollama via Homebrew..."
  brew install ollama
fi

echo "Starting Ollama background service if needed..."
if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  nohup ollama serve >/tmp/ollama.log 2>&1 &
  sleep 3
fi

echo "Pulling lightweight Vision model (qwen2.5vl:3b) ideal for Apple M4 16GB..."
ollama pull qwen2.5vl:3b
echo "Done! Stock Studio will auto-detect Ollama Vision on http://127.0.0.1:11434."
