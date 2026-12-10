#!/bin/bash
# Double-click in Finder to start CLEAR and open it in the browser (macOS).
# Set CLEAR_MODEL first to use your fine-tuned model, e.g. in ~/.zshrc:
#   export CLEAR_MODEL=/path/to/models/whisper_small_fe_prompt
cd "$(dirname "$0")/.." || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "First run: creating .venv and installing (a few minutes)…"
  python3 -m venv .venv && .venv/bin/pip install -q -e ".[server,vad,fast]" || exit 1
fi
exec .venv/bin/python app.py --open
