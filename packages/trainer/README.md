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
| `test` | pytest, onnx, numpy, onnxruntime, onnx-ir, ml_dtypes | unit tests, including real q4 quantization |
| `train` | torch, transformers 4.57.x, peft, trl, datasets, accelerate | `train`, `eval` |
| `publish` | huggingface_hub | `gate` (previous report), `publish`, `pipeline` |
| `export` | onnxruntime >= 1.30, onnx-ir, ml_dtypes | `export-onnx` (q4f16 conversion) |
| `optimum` | optimum[onnxruntime], optimum-onnx, onnxruntime >= 1.30, onnx-ir, ml_dtypes | `export-onnx` with the `optimum` backend |

## Commands

```bash
local-rag-ft dataset     --config rag-chat.config.json --corpus corpus.json --eval-questions eval-questions.json
local-rag-ft train
local-rag-ft eval [--retrieval-only] [--k N]
local-rag-ft eval-retrieval [--k N] [--out PATH] [--json]
local-rag-ft eval-diff <baseline.json> <candidate.json> [--out PATH] [--json]
local-rag-ft sweep-thresholds [--core-token-floor ...] [--min-cosine-score ...] [--min-hybrid-score ...] [--typo-weight ...] [--prefix-weight ...]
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
| `evaluate.py`, `score.py`, `questions.py` | deterministic rubric, sentence-level citation grounding, slices & multi-turn `priorQuery` |
| `retrieval_eval.py`, `diff.py`, `sweep.py` | model-free retrieval eval (`Hit@k`, `MRR`, `Recall@k`), paired `eval-diff`, and threshold sweeps |
| `gate.py`, `pipeline.py` | thresholds and the gate, export, publish sequence |
| `q4f16.py`, `export_onnx.py` | Transformers.js cache contract, q4 to q4f16, backends |
| `publish.py`, `bump.py` | Hugging Face upload and model card, manifest update |

## Dataset

Each example holds the production system prompt (rendered by the bridge), a few retrieved-style chunks and a target answer: two leading sentences of the chunk plus a `[heading](href)` citation, the configured refusal text, or the configured greeting reply. Refusal examples cover the reasons in `trainer.refusalReasons` and make up `trainer.refusalRatio` of the training set. Every evaluation question is excluded from the dataset. Query templates are generic by default and replaced through `trainer.dataset`.

## Tests

`tests/` covers config, dataset, bridge (a scripted bridge and the real built `dist/cli/bridge.js`), score, gate (many question counts), q4f16, export backend selection and command construction, evaluation, the pipeline, publish, the CLI, bump, and the portfolio adapter example. The tests marked `bridge` need `packages/runtime/dist`; they build it when `node_modules` exists there, and `LOCAL_RAG_REQUIRE_BRIDGE=1` turns a missing build into a failure.

## Faithfulness breakdown, checkpoint selection, LLM judge & benchmarks

- **Faithfulness breakdown:** `evaluate.py` reports `breakdown` (`answered`, `refused`, `overall` counts of `faithful`, `unsupported`, and `non_answer`) alongside all existing gate fields.
- **Evaluated-answer checkpoint selection:** pass `--select-best-checkpoint` to `local-rag-ft train` (or set `trainer.lora.selectCheckpointByEval: true`) to evaluate saved `checkpoint-*` directories and merge the top-ranked checkpoint on faithfulness and abstention rather than lowest loss.
- **Optional dev-only LLM judge:** pass `--llm-judge` to `local-rag-ft eval` with `LOCAL_RAG_JUDGE_URL`, `LOCAL_RAG_JUDGE_API_KEY`, and `LOCAL_RAG_JUDGE_MODEL`. Disabled by default; the deterministic CI gate is unchanged.
- **Baseline benchmark:** run `local-rag-ft benchmark --baseline-preset occ-rag-0.6b-onnx` (or `--baseline-model <id-or-path>`) to compare a baseline against the fine-tuned model and write `benchmark-report.json` and `benchmark-report.md`.
- **Custom retriever forwarding:** `Bridge.from_project` passes a custom retriever module to `local-rag-bridge prepare --retriever`. It is resolved from the `local-rag-ft --retriever <module.mjs>` flag, then `LOCAL_RAG_RETRIEVER`, then `trainer.bridge.retriever` in the config (relative paths resolve against the config directory), so dataset evaluation and benchmarks use the same retriever as the browser.
- **Model-free retrieval evaluation:** `local-rag-ft eval-retrieval` (or `local-rag-ft eval --retrieval-only`) runs only `local-rag-bridge prepare` (no LLM) and reports `Hit@1`, `Hit@k`, `MRR`, `Recall@k`, answerable coverage, refusal `abstentionAccuracy`, and `bySlice` breakdowns using optional `relevantChunkIds`, `slice`, and `priorQuery` fields in `eval-questions.json`.
- **Paired question-by-question diff:** `local-rag-ft eval-diff <baseline.json> <candidate.json>` pairs questions by `id` for both full and retrieval-only reports, listing exact wins, regressions, and `sourceIds` diffs.
- **Deterministic sentence-level citation grounding:** `score.py` checks lexical and numeric overlap between each sentence and its cited `[n]` passages, recording per-question and aggregate `citationGrounding` metrics without an LLM judge.
- **Model-free threshold sweep:** `local-rag-ft sweep-thresholds` sweeps `coreTokenFloor`, `minCosineScore`, `minHybridScore`, `typoWeight`, and `prefixWeight` in a single bridge process, reporting ranked configs, the Pareto frontier (answerable quality vs. abstention accuracy), and a recommended `retriever` config snippet.
- **Hybrid bridge & passage citations:** `Bridge.from_project` automatically forwards `retriever.hybrid.embeddingsPath` via `--embeddings`, and `Rubric.from_project` / `dataset.py` honor `prompt.citationStyle` (`markdown`, `passage`, or `both`).
