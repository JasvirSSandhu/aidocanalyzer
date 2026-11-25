#!/usr/bin/env bash
# run.sh - start the AI Contract Analyzer web app (macOS / Linux)
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -f ".venv/bin/activate" ]; then
    echo "The virtual environment is missing. Run ./setup.sh first."
    exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate
echo "Starting the app at http://localhost:8501  (press Ctrl+C to stop)"
streamlit run app.py
