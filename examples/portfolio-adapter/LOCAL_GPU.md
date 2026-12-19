# Local GPU comparison runs

Train and compare five small models on a local Linux CUDA machine (RTX 5060 Ti) against the portfolio corpus, without a GitHub self-hosted runner. Each preset lives in `models/<preset>/` and keeps the same retriever, prompt, eval questions and gate as the portfolio adapter.

| Preset | Base model | License | Export | Notes |
| --- | --- | --- | --- | --- |
| `qwen2.5-0.5b-instruct` | `Qwen/Qwen2.5-0.5B-Instruct` | Apache-2.0 | `optimum` | Base ONNX reference: `onnx-community/Qwen2.5-0.5B-Instruct` |
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B` | Apache-2.0 | `optimum` | `enableThinking: false`. Base ONNX reference: `onnx-community/Qwen3-0.6B-ONNX` |
| `gemma-3-270m-it` | `google/gemma-3-270m-it` | Gemma Terms | `optimum` | Gated repo: accept the Gemma Terms and set `HF_TOKEN` |
| `smollm2-135m-instruct` | `HuggingFaceTB/SmolLM2-135M-Instruct` | Apache-2.0 | `optimum` | Base ONNX reference: `onnx-community/SmolLM2-135M-Instruct-ONNX` |
| `picolm-v4-85m-instruct` | `aethertp/PicoLM-V4-85M-Instruct` | Apache-2.0 | `optimum` | Qwen3 architecture, 2048 context, no prebuilt ONNX. `trainer.foldSystemIntoUser` and `browser.foldSystemIntoUser` are both true so training and the browser see the same user turn |

Every preset sets `trainer.lora.targetModules` to the decoder projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), `trainer.exportBackend` to `optimum`, a distinct `trainer.hfRepo` under `JNZader/…`, and `browser.downloadLabels` for the q4 / q4f16 graphs.

PicoLM download labels are estimates until the first export. The other labels follow the published onnx-community q4 and q4f16 files.

## One-shot helper

```bash
cd examples/portfolio-adapter
PORTFOLIO_2025=/path/to/portfolio-2025 ./run-local-gpu.sh qwen2.5-0.5b-instruct
```

The helper dumps `corpus.json` when `PORTFOLIO_2025` is set, then runs dataset, a baseline eval of the untuned weights, train, eval, eval-diff, benchmark, gate and export-onnx. Publish runs only with `--publish` or `PUBLISH=1`.

## Step by step

### 1. Dump `corpus.json` from portfolio-2025

```bash
cd /path/to/portfolio-2025
npm ci
uv python install 3.12
uv sync --directory ml --extra test
uv run --directory ml python -m portfolio_ft.corpus
cp ml/data/corpus.json /path/to/local-rag-chat/examples/portfolio-adapter/corpus.json
```

`npm ci` installs the Vitest snapshot builder. `uv sync --directory ml --extra test` installs the Python corpus module. `portfolio_ft.corpus` runs `buildPublishedSnapshot` and writes `ml/data/corpus.json`.

### 2. Build the bridge and install the trainer

```bash
cd /path/to/local-rag-chat/packages/runtime
npm ci
npm run build

cd ../trainer
uv python install 3.12
uv sync --frozen --extra train --extra publish --extra export --extra optimum
export LOCAL_RAG_BRIDGE='node "/path/to/local-rag-chat/packages/runtime/dist/cli/bridge.js"'
```

CUDA must be visible (`nvidia-smi`). The train extra installs the `cu128` PyTorch wheel used by the RTX 5060 Ti (`sm_120`).

For Gemma, accept the terms at [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it) and export `HF_TOKEN`.

### 3. Run one preset

Replace `PRESET` with one of the directory names above.

```bash
PRESET=qwen3-0.6b
ADAPTER=/path/to/local-rag-chat/examples/portfolio-adapter
WORKDIR="$ADAPTER/runs/$PRESET"

uv run --directory /path/to/local-rag-chat/packages/trainer local-rag-ft dataset \
  --config "$ADAPTER/models/$PRESET/rag-chat.config.json" \
  --manifest "$ADAPTER/models/$PRESET/small-model.json" \
  --corpus "$ADAPTER/corpus.json" \
  --eval-questions "$ADAPTER/eval-questions.json" \
  --workdir "$WORKDIR"

# Baseline: score the untuned base weights before LoRA.
BASE_MODEL="$(python3 - "$ADAPTER/models/$PRESET/small-model.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8"))["baseModel"])
PY
)"
uv run --directory /path/to/local-rag-chat/packages/trainer python - "$BASE_MODEL" "$WORKDIR/base-model" <<'PY'
from huggingface_hub import snapshot_download
import sys
snapshot_download(sys.argv[1], local_dir=sys.argv[2])
PY
uv run --directory /path/to/local-rag-chat/packages/trainer local-rag-ft eval \
  --config "$ADAPTER/models/$PRESET/rag-chat.config.json" \
  --manifest "$ADAPTER/models/$PRESET/small-model.json" \
  --corpus "$ADAPTER/corpus.json" \
  --eval-questions "$ADAPTER/eval-questions.json" \
  --workdir "$WORKDIR" \
  --merged "$WORKDIR/base-model"
cp "$WORKDIR/eval-report.json" "$WORKDIR/eval-baseline.json"

uv run --directory /path/to/local-rag-chat/packages/trainer local-rag-ft train \
  --config "$ADAPTER/models/$PRESET/rag-chat.config.json" \
  --manifest "$ADAPTER/models/$PRESET/small-model.json" \
  --corpus "$ADAPTER/corpus.json" \
  --eval-questions "$ADAPTER/eval-questions.json" \
  --workdir "$WORKDIR"

uv run --directory /path/to/local-rag-chat/packages/trainer local-rag-ft eval \
  --config "$ADAPTER/models/$PRESET/rag-chat.config.json" \
  --manifest "$ADAPTER/models/$PRESET/small-model.json" \
  --corpus "$ADAPTER/corpus.json" \
  --eval-questions "$ADAPTER/eval-questions.json" \
  --workdir "$WORKDIR"

uv run --directory /path/to/local-rag-chat/packages/trainer local-rag-ft eval-diff \
  "$WORKDIR/eval-baseline.json" "$WORKDIR/eval-report.json"

uv run --directory /path/to/local-rag-chat/packages/trainer local-rag-ft benchmark \
  --config "$ADAPTER/models/$PRESET/rag-chat.config.json" \
  --manifest "$ADAPTER/models/$PRESET/small-model.json" \
  --corpus "$ADAPTER/corpus.json" \
  --eval-questions "$ADAPTER/eval-questions.json" \
  --workdir "$WORKDIR" \
  --baseline-preset base

uv run --directory /path/to/local-rag-chat/packages/trainer local-rag-ft gate \
  --config "$ADAPTER/models/$PRESET/rag-chat.config.json" \
  --manifest "$ADAPTER/models/$PRESET/small-model.json" \
  --corpus "$ADAPTER/corpus.json" \
  --eval-questions "$ADAPTER/eval-questions.json" \
  --workdir "$WORKDIR"

uv run --directory /path/to/local-rag-chat/packages/trainer local-rag-ft export-onnx \
  --config "$ADAPTER/models/$PRESET/rag-chat.config.json" \
  --manifest "$ADAPTER/models/$PRESET/small-model.json" \
  --corpus "$ADAPTER/corpus.json" \
  --eval-questions "$ADAPTER/eval-questions.json" \
  --workdir "$WORKDIR"

HF_TOKEN=... uv run --directory /path/to/local-rag-chat/packages/trainer local-rag-ft publish \
  --config "$ADAPTER/models/$PRESET/rag-chat.config.json" \
  --manifest "$ADAPTER/models/$PRESET/small-model.json" \
  --corpus "$ADAPTER/corpus.json" \
  --eval-questions "$ADAPTER/eval-questions.json" \
  --workdir "$WORKDIR"
```

The baseline `eval --merged` scores the untuned weights. After the fine-tune, `eval-diff` compares `eval-baseline.json` with `eval-report.json`, and `benchmark --baseline-preset base` writes the side-by-side faithfulness table. Publish still requires a passing gate and an explicit publish step.

To compare against a published ONNX build instead of the PyTorch base, pass `--baseline-model onnx-community/Qwen2.5-0.5B-Instruct` (or the matching onnx-community repo). That flag loads the repo's default graph unless the local directory or Hub snapshot is configured otherwise. PicoLM has no prebuilt ONNX; export it with `optimum` after the merge.

Repeat the block for the other four presets, each with its own `WORKDIR`.
