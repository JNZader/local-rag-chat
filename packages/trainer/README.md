# local-rag-ft

RAG-style LoRA fine-tuning, evaluation, gating, ONNX export and publishing for small local chat models. Python 3.12 or newer, managed with uv, tested with pytest.

```bash
uv sync --extra test        # no torch or CUDA needed
uv run --extra test pytest
uv run local-rag-ft --help
```

Optional extras (torch is resolved from the `cu128` index configured in `pyproject.toml`):

| Extra | Adds | Used by |
| --- | --- | --- |
| `test` | pytest, onnx, numpy | unit tests |
| `train` | torch, transformers, peft, trl, datasets, accelerate | `train`, `eval` |
| `publish` | huggingface_hub | `gate` (previous report), `publish`, `pipeline` |
| `export` | onnxruntime >= 1.30 | `export-onnx` (q4f16 conversion) |
| `optimum` | optimum[exporters], onnxruntime >= 1.30 | `export-onnx` with the `optimum` backend |

## Commands

```bash
local-rag-ft dataset     --config rag-chat.config.json --corpus corpus.json --eval-questions eval-questions.json
local-rag-ft train
local-rag-ft eval
local-rag-ft gate        [--min-useful N] [--min-useful-ratio R]
local-rag-ft export-onnx
HF_TOKEN=... local-rag-ft publish
HF_TOKEN=... local-rag-ft pipeline      # gate, export-onnx, publish
local-rag-ft bump        [--revision REV]
```

Every command accepts `--config`, `--manifest`, `--corpus`, `--eval-questions` and `--workdir`. Files land in the working directory: `train.jsonl`, `heldout.jsonl`, `merged/`, `eval-report.json`, `onnx-export/`, `revision.txt`, `vendor/`.

`FT_REPO` overrides the Hugging Face repo, `FT_MIN_USEFUL` the useful-score floor, and `LOCAL_RAG_BRIDGE` the bridge command.

## Modules

| Module | Role |
| --- | --- |
| `config.py` | loads and validates the consumer files |
| `bridge.py` | runs `local-rag-bridge` over stdin/stdout JSON |
| `dataset.py` | extractive RAG examples, refusal and greeting examples, held-out split, no teacher model |
| `train_lora.py` | LoRA SFT, merge |
| `evaluate.py`, `score.py`, `questions.py` | deterministic rubric over any number of questions |
| `gate.py`, `pipeline.py` | thresholds and the gate, export, publish sequence |
| `q4f16.py`, `export_onnx.py` | Transformers.js cache contract, q4 to q4f16, backends |
| `publish.py`, `bump.py` | Hugging Face upload and model card, manifest update |

## Dataset

Each example holds the production system prompt (rendered by the bridge), a few retrieved-style chunks and a target answer: two leading sentences of the chunk plus a `[heading](href)` citation, the configured refusal text, or the configured greeting reply. Refusal examples cover the reasons in `trainer.refusalReasons` and make up `trainer.refusalRatio` of the training set. Every evaluation question is excluded from the dataset. Query templates are generic by default and replaced through `trainer.dataset`.

## Tests

`tests/` covers config, dataset, bridge (a scripted bridge and the real built `dist/cli/bridge.js`), score, gate (many question counts), q4f16, export backend selection and command construction, evaluation, the pipeline, publish, the CLI, bump, and the portfolio adapter example. The tests marked `bridge` need `packages/runtime/dist`; they build it when `node_modules` exists there, and `LOCAL_RAG_REQUIRE_BRIDGE=1` turns a missing build into a failure.
