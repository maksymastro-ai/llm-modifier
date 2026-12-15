#!/usr/bin/env bash
# LLM Modifier launcher for Linux & macOS (runs from source).
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ ! -d .venv ]; then
  echo "🧠 First start: setting things up (this takes a few minutes, only once)…"
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  if [ "$(uname)" = "Linux" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
    # no NVIDIA GPU: the CPU build of PyTorch is ~10x smaller
    .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  fi
  .venv/bin/python -m pip install -r requirements.txt
fi
exec .venv/bin/python -m llm_modifier "$@"
