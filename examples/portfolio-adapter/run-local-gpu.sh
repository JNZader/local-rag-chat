#!/usr/bin/env bash
# Run one portfolio comparison preset on a local Linux CUDA machine.
# Usage:
#   PORTFOLIO_2025=/path/to/portfolio-2025 ./run-local-gpu.sh qwen2.5-0.5b-instruct
# Presets: qwen2.5-0.5b-instruct qwen3-0.6b gemma-3-270m-it
#          smollm2-135m-instruct picolm-v4-85m-instruct
set -euo pipefail

PRESET="${1:-}"
if [[ -z "$PRESET" ]]; then
  echo "usage: $0 <preset>" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "$0")" && pwd)"
TOOLKIT="$(cd "$ROOT/../.." && pwd)"
PRESET_DIR="$ROOT/models/$PRESET"
if [[ ! -f "$PRESET_DIR/rag-chat.config.json" ]]; then
  echo "unknown preset: $PRESET" >&2
  exit 2
fi

WORKDIR="${WORKDIR:-$ROOT/runs/$PRESET}"
CORPUS="${CORPUS:-$ROOT/corpus.json}"
PORTFOLIO_2025="${PORTFOLIO_2025:-}"

mkdir -p "$WORKDIR"

if [[ ! -s "$CORPUS" ]]; then
  if [[ -z "$PORTFOLIO_2025" ]]; then
    echo "corpus.json is missing. Dump it from portfolio-2025 first:" >&2
    echo "  (cd /path/to/portfolio-2025 && npm ci && uv run --directory ml python -m portfolio_ft.corpus)" >&2
    echo "  cp /path/to/portfolio-2025/ml/data/corpus.json $ROOT/corpus.json" >&2
    exit 1
  fi
  (cd "$PORTFOLIO_2025" && uv run --directory ml python -m portfolio_ft.corpus)
  cp "$PORTFOLIO_2025/ml/data/corpus.json" "$CORPUS"
fi

if [[ "$PRESET" == "gemma-3-270m-it" && -z "${HF_TOKEN:-}" ]]; then
  echo "google/gemma-3-270m-it is gated. Accept the Gemma Terms on Hugging Face and export HF_TOKEN." >&2
  exit 1
fi

RUNTIME="$TOOLKIT/packages/runtime"
TRAINER="$TOOLKIT/packages/trainer"
if [[ ! -f "$RUNTIME/dist/cli/bridge.js" ]]; then
  (cd "$RUNTIME" && npm ci && npm run build)
fi

export LOCAL_RAG_BRIDGE="node $RUNTIME/dist/cli/bridge.js"
cd "$TRAINER"
uv sync --frozen --extra train --extra publish --extra export --extra optimum

COMMON=(
  --config "$PRESET_DIR/rag-chat.config.json"
  --manifest "$PRESET_DIR/small-model.json"
  --corpus "$CORPUS"
  --eval-questions "$ROOT/eval-questions.json"
  --workdir "$WORKDIR"
)

BASE_MODEL="$(python3 -c "import json; print(json.load(open('$PRESET_DIR/small-model.json'))['baseModel'])")"
BASE_DIR="$WORKDIR/base-model"

uv run --no-sync local-rag-ft dataset "${COMMON[@]}"

uv run --no-sync python - "$BASE_MODEL" "$BASE_DIR" <<'PY'
from huggingface_hub import snapshot_download
import sys
snapshot_download(sys.argv[1], local_dir=sys.argv[2])
PY

uv run --no-sync local-rag-ft eval "${COMMON[@]}" --merged "$BASE_DIR"
cp "$WORKDIR/eval-report.json" "$WORKDIR/eval-baseline.json"

uv run --no-sync local-rag-ft train "${COMMON[@]}"
uv run --no-sync local-rag-ft eval "${COMMON[@]}"
uv run --no-sync local-rag-ft eval-diff "$WORKDIR/eval-baseline.json" "$WORKDIR/eval-report.json"
uv run --no-sync local-rag-ft benchmark "${COMMON[@]}" --baseline-preset base
uv run --no-sync local-rag-ft gate "${COMMON[@]}"
uv run --no-sync local-rag-ft export-onnx "${COMMON[@]}"
if [[ -n "${HF_TOKEN:-}" ]]; then
  uv run --no-sync local-rag-ft publish "${COMMON[@]}"
else
  echo "skipping publish: HF_TOKEN is not set"
fi
