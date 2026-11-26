#!/usr/bin/env bash
# Upload a trained model folder (weights + clear_config.json + MODEL_CARD as README) to the Hugging Face Hub.
# Run `hf auth login` (or `huggingface-cli login`) yourself first.
#   scripts/push_to_hub.sh models/whisper_small_fe_prompt <your-username>/whisper-small-mucs-fe-prompt [--private]
set -euo pipefail
SRC=${1:?model dir}; REPO=${2:?hub repo id}; shift 2
[ -f "$SRC/README.md" ] || cp "$(dirname "$0")/../MODEL_CARD.md" "$SRC/README.md"
if command -v hf >/dev/null; then
  hf repo create "$REPO" --repo-type model "$@" --exist-ok
  hf upload "$REPO" "$SRC" . --repo-type model --exclude "*_ckpt/*" "checkpoint-*"
else
  huggingface-cli repo create "$REPO" --type model "$@" -y || true
  huggingface-cli upload "$REPO" "$SRC" . --repo-type model
fi
echo "https://huggingface.co/$REPO"
