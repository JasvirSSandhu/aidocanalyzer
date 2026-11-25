#!/usr/bin/env bash
# ==========================================================================
#  setup.sh - one-click setup for the AI Contract Analyzer (macOS / Linux)
#  Creates .venv, installs requirements, copies .env, downloads the two
#  neural models and generates the sample contracts.
# ==========================================================================
set -euo pipefail
cd "$(dirname "$0")"
echo
echo "=== AI Contract Analyzer - setup ==="

PY=""
for candidate in python3.12 python3.11 python3.10 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 &&
       "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        PY="$candidate"
        break
    fi
done
if [ -z "$PY" ]; then
    echo "Python 3.10+ was not found."
    echo "macOS:  brew install python@3.11      Ubuntu/Debian:  sudo apt install python3.11 python3.11-venv"
    exit 1
fi
echo "Using: $PY ($($PY --version))"

if [ ! -x ".venv/bin/python" ]; then
    echo "[1/5] Creating virtual environment .venv ..."
    "$PY" -m venv .venv
else
    echo "[1/5] Virtual environment .venv already exists"
fi

echo "[2/5] Installing packages (first time takes a few minutes) ..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

echo "[3/5] Preparing .env ..."
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "      created .env from .env.example - add a free Groq key there for LLM mode"
else
    echo "      .env already exists - left unchanged"
fi

echo "[4/5] Downloading neural models (~200 MB, first time only) ..."
.venv/bin/python download_models.py

echo "[5/5] Generating sample contracts ..."
.venv/bin/python data_generator.py

echo
echo "Setup complete - run ./run.sh"
