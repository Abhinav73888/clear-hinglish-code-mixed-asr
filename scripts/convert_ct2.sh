#!/usr/bin/env bash
# Convert a fine-tuned Hugging Face Whisper folder to CTranslate2 for faster-whisper.
#   scripts/convert_ct2.sh models/whisper_small_fe_prompt [int8_float16|int8|float16]
# Output: <model>-ct2/ (the "-ct2" suffix makes CLEAR_BACKEND=auto pick faster-whisper).
set -euo pipefail
SRC=${1:?usage: convert_ct2.sh <hf_model_dir> [quantization]}
Q=${2:-int8_float16}
OUT="${SRC%/}-ct2"
COPY=(tokenizer.json preprocessor_config.json)
[ -f "$SRC/clear_config.json" ] && COPY+=(clear_config.json)
ct2-transformers-converter --model "$SRC" --output_dir "$OUT" --quantization "$Q" --copy_files "${COPY[@]}" --force
echo "wrote $OUT"
