# local-rag-chat

A small retrieval-grounded chat that runs in the visitor's browser, plus the pipeline that fine-tunes, gates, exports and publishes the model behind it.

The repository is a monorepo with two packages that share one consumer-owned configuration file:

| Package | Language | Name | Purpose |
| --- | --- | --- | --- |
| [`packages/runtime`](packages/runtime) | TypeScript (ESM) | `@local-rag-chat/runtime` | Tokenizer, BM25 retriever, grounded prompt builder, link filter, in-browser inference engine, React hook, and the `local-rag-bridge` CLI |
| [`packages/trainer`](packages/trainer) | Python 3.12+ | `local-rag-ft` | Dataset builder, LoRA fine-tune, deterministic evaluation and gate, ONNX export, Hugging Face publishing, manifest bump |
| [`examples/portfolio-adapter`](examples/portfolio-adapter) | JSON | n/a | A complete consumer configuration |

Retrieval and prompt construction exist once, in TypeScript. The trainer calls the same code through `local-rag-bridge` (JSON over stdin/stdout), so training prompts, evaluation prompts and browser prompts cannot drift apart.

## What a consumer provides

Four files, all plain JSON:

| File | Read by | Content |
| --- | --- | --- |
| `rag-chat.config.json` | runtime, bridge, trainer | locales, retriever tuning, prompt wording, sentinels, link policy, browser model settings, and a `trainer` section |
| `corpus.json` | bridge, trainer | the chunks to retrieve from: `{ "chunks": [...] }` |
| `eval-questions.json` | trainer | any number of fixed evaluation questions |
| `small-model.json` | runtime, trainer | which published model the browser loads; updated by `local-rag-ft bump` |

Nothing about a specific site is built in: no routes, no CMS, no hard-coded refusal text, no fixed number of evaluation questions.

## Quick start

Requirements: Node (`engines` declares 20 or newer; CI runs 22), Python 3.12 or newer, and [uv](https://docs.astral.sh/uv/). Training and export additionally need a CUDA GPU.

```bash
# runtime: install, typecheck, build, test
cd packages/runtime
npm install
npm run typecheck
npm run build
npm test

# try the bridge on the example adapter
echo '{"items":[{"id":"q1","query":"¿Qué es APiGen?","locale":"es","path":"/proyectos/apigen"}]}' \
  | node dist/cli/bridge.js prepare \
      --config ../../examples/portfolio-adapter/rag-chat.config.json \
      --corpus ../../examples/portfolio-adapter/corpus.sample.json

# trainer: CPU unit tests (no torch, no CUDA)
cd ../trainer
uv sync --extra test
uv run --extra test pytest
```

The trainer tests that call the real bridge need `packages/runtime/dist` to exist. They build it automatically when `packages/runtime/node_modules` is present, and set `LOCAL_RAG_REQUIRE_BRIDGE=1` to fail instead of skip when it cannot be built.

## Runtime package

```bash
npm install @local-rag-chat/runtime
```

| Import | Contents |
| --- | --- |
| `@local-rag-chat/runtime` | `core` and `browser` together |
| `@local-rag-chat/runtime/core` | types, config validation, tokenizer, retriever, prompt builder, `filterUngroundedLinks`, `stripThinking`, `createPathParser`, `prepareTurn` |
| `@local-rag-chat/runtime/browser` | capability probe, session reducer, engine, worker protocol and controller, `runLocalAnswer`, small-model manifest validator and resolver, log merge |
| `@local-rag-chat/runtime/react` | `useLocalQa(config)` |
| `@local-rag-chat/runtime/cli` | Node-only helpers: `copyOrtWasm`, bridge commands |
| `@local-rag-chat/runtime/worker` | the module worker entry |

`react`, `@huggingface/transformers` and `onnxruntime-web` are optional peer dependencies. Pure TypeScript or Node consumers need none of them.

### Browser engine and workers

`createLocalEngine` takes a `createWorker` factory, so a bundler can own the worker URL. Next.js builds classic workers and Vite builds module workers; the factory is where that choice lives:

```ts
import { createLocalEngine } from '@local-rag-chat/runtime/browser';

// Next.js: classic worker
createLocalEngine({
  model,
  createWorker: () => new Worker(new URL('./qa.worker.ts', import.meta.url)),
});

// Vite: module worker
createLocalEngine({
  model,
  createWorker: () => new Worker(new URL('./qa.worker.ts', import.meta.url), { type: 'module' }),
});
```

`qa.worker.ts` is a small file you own that wires Transformers.js to the shared message handler (this is what the package's own `@local-rag-chat/runtime/worker` entry does):

```ts
import { env, pipeline, TextStreamer } from '@huggingface/transformers';
import { createWorkerController } from '@local-rag-chat/runtime/browser';

const controller = createWorkerController(
  {
    env,
    pipeline,
    createStreamer: (tokenizer, onText) =>
      new TextStreamer(tokenizer, { skip_prompt: true, skip_special_tokens: true, callback_function: onText }),
  },
  (message) => self.postMessage(message),
);
self.onmessage = (event) => void controller.handle(event.data);
```

Without `createWorker`, the engine loads the package's own module worker.

The worker is parameterized by messages, not by constants: the `load` message carries the model id, revision, dtype, generation parameters and optional `wasmPaths`.

To serve ONNX Runtime's wasm files from your own origin (so a strict Content-Security-Policy does not need a CDN), run `npx local-rag-copy-ort-wasm` in a project that depends on `onnxruntime-web`; it copies the asyncify pair into `public/ort`. Pass `--out <dir>` for another location.

### `local-rag-bridge`

```text
local-rag-bridge render  --config rag-chat.config.json
local-rag-bridge prepare --config rag-chat.config.json --corpus corpus.json
```

Both read a JSON request on stdin and write a JSON response on stdout. Errors are `{"error": "..."}` on stderr with exit code 1.

* `render` takes `{"items":[{"id","locale","preferSlug","query","chunks":[...]}]}` and returns `{"items":[{"id","system","question"}]}`.
* `prepare` takes `{"items":[{"id","query","locale","path","priorQuery"}]}` and returns, for each item, either `{"kind":"canned","reason","text"}` (greeting or no evidence, no model call needed) or `{"kind":"generate","system","question","chunks"}`.

## Trainer package

`local-rag-ft` subcommands, in pipeline order:

| Command | What it does | Needs |
| --- | --- | --- |
| `dataset` | Builds `train.jsonl` and `heldout.jsonl` from the corpus. Prompts come from the bridge. | Node bridge |
| `train` | LoRA SFT with Unsloth when it imports, otherwise TRL + PEFT; merges the adapter | `train` extra, CUDA |
| `eval` | Scores the merged model with production retrieval and a greedy decode; writes `eval-report.json` | `train` extra, CUDA, Node bridge |
| `gate` | Applies the publish gate to the report and records the decision | `publish` extra (reads the previous report) |
| `export-onnx` | Exports q4 and q4f16 ONNX with the configured backend | `export` extra (`optimum` extra for that backend) |
| `publish` | Uploads the exported folder to Hugging Face and tags the revision; refuses without a passing gate | `publish` extra, `HF_TOKEN` |
| `pipeline` | `gate`, then `export-onnx`, then `publish` | all of the above |
| `bump` | Writes the published revision into `small-model.json` | none |

Common options: `--config`, `--manifest`, `--corpus`, `--eval-questions`, `--workdir` (defaults: `rag-chat.config.json`, `small-model.json`, `corpus.json`, `eval-questions.json`, `artifacts`).

The bridge command is resolved in this order: the `LOCAL_RAG_BRIDGE` environment variable, `trainer.bridge.command` in the config, `packages/runtime/dist/cli/bridge.js` in this workspace, then `local-rag-bridge` on `PATH`.

### Gate

A revision is published only when all of these hold:

* the useful count (`faithful` or `refusal-correct`) reaches the threshold. The threshold is `trainer.gate.minUseful`, `trainer.gate.minUsefulRatio`, or both (the larger applies). With neither set it is two thirds of the questions, rounded up. The command-line flags `--min-useful` and `--min-useful-ratio`, and the `FT_MIN_USEFUL` environment variable, override the config.
* every question marked `refusal` was labelled `refusal-correct` (`trainer.gate.requireRefusals`, default true)
* invented answers do not exceed those of the previously published report, when one exists
* questions generated from changed corpus content stay within `trainer.gate.maxAutoInvented` invented URLs (default 0)

An answer is *invented* when a markdown link or bare URL is neither a retrieved chunk's `href`, nor text inside a retrieved chunk, nor an entry of `links.allowedPaths`. The rubric is deterministic; no judge model is involved.

### Export backends

`trainer.exportBackend` (or `exportBackend` in `small-model.json`) selects the exporter:

| Backend | For | How |
| --- | --- | --- |
| `lfm-onnx-export` | LFM models | Clones [Liquid4All/onnx-export](https://github.com/Liquid4All/onnx-export) at commit `5ae758991464f2acd77c4ba5b654a9f32dbd60ea`, runs `lfm2-export` for q4 (block size 32), then derives q4f16 with `onnxruntime.transformers.float16` and rewrites the cache inputs and outputs to fp16 |
| `optimum` | standard decoder-only models such as Qwen | `optimum-cli export onnx --task text-generation-with-past`, then 4-bit block quantization with ONNX Runtime, then the same q4f16 derivation |

A mismatched pair (an LFM base with `optimum`, or a non-LFM base with `lfm-onnx-export`) is rejected before any work starts. After either backend, the q4 graph is checked against the Transformers.js cache contract (input and output names, fp32 logits) before q4f16 is written.

The unit tests cover backend selection, command construction and the post-export steps with fakes. They do not run an export; that needs the `export` or `optimum` extra and real weights.

### Licensing

The code in this repository is MIT. Model weights carry the license of their base model, and a fine-tune is a derivative of it.

* **LFM models** (for example `LiquidAI/LFM2.5-350M`) are under the LFM Open License 1.0, which has commercial-use conditions. Read it before shipping the weights in a product. Generated model cards name `lfm1.0`.
* **Other base models** (for example Qwen) have their own licenses, and the license can differ between sizes of the same family. Check the model card of the exact checkpoint you train. For anything other than LFM, the generated card uses `license: other` with a link to the base model's license file. Set `trainer.publish.license` (`{ "id": "apache-2.0" }`, for instance) once you have verified it.
* `onnx-export` and the other tools the pipeline invokes have their own licenses.

## Reusable retrain workflow

[`.github/workflows/retrain-reusable.yml`](.github/workflows/retrain-reusable.yml) is a `workflow_call` workflow that a consumer repository calls:

```yaml
jobs:
  retrain:
    permissions:
      contents: write
      pull-requests: write
    uses: JNZader/local-rag-chat/.github/workflows/retrain-reusable.yml@main
    with:
      corpus_command: npm run build:corpus
      hf_repo: your-user/your-chat-model-ONNX
      min_useful: '8'
    secrets:
      HF_TOKEN: ${{ secrets.HF_TOKEN }}
```

| Input | Default | Meaning |
| --- | --- | --- |
| `corpus_command` (required) | | Shell command run from the consumer root that writes `corpus_path` |
| `config_path` | `rag-chat.config.json` | |
| `eval_questions_path` | `eval-questions.json` | |
| `manifest_path` | `small-model.json` | Read, then bumped in the pull request |
| `corpus_path` | `corpus.json` | Where `corpus_command` writes |
| `hf_repo` | manifest `id` | Hugging Face repo to publish to |
| `min_useful` | from config | Absolute useful-score floor |
| `gpu_lock_path` | `/tmp/gpu-retrain.lock` | File locked with `flock` |
| `gpu_lock_timeout_minutes` | `240` | How long to wait for the lock |
| `runner_labels` | `["self-hosted","linux","gpu"]` | JSON array |
| `workdir` | `artifacts` | |
| `python_extras` | `train publish export optimum` | Drop `optimum` only for the LFM exporter |
| `toolkit_repository`, `toolkit_ref` | `JNZader/local-rag-chat`, `main` | Which copy of this toolkit to run |
| `base_branch` | `main` | Target of the bump pull request |
| `commit_author_name`, `commit_author_email` | `Javier Zader`, GitHub noreply address | Author of the bump commit |

Training and evaluation run while holding an exclusive `flock` on `gpu_lock_path`, so repositories that share one GPU on the same runner machine queue instead of competing for VRAM. The lock is released when the step ends. The job then runs gate, export and publish, uploads `eval-report.json` as an artifact, commits the bumped manifest on a `bot/chat-model-<revision>` branch and opens a pull request. The commit has a single author and no trailers.

The workflow has no pull-request trigger of its own. Call it from `push` to the corpus paths or from `workflow_dispatch`, and register the runner with the labels you pass in `runner_labels`.

## Configuration reference

`rag-chat.config.json` (all sections except `locales` are optional):

```jsonc
{
  "version": 1,
  "locales": { "default": "en", "supported": ["en", "es"], "names": { "en": "English" } },
  "retriever": {
    "topK": 4,                  // chunks returned
    "coreTokenFloor": 0.25,     // share of the question's tokens a chunk must contain
    "k1": 1.2, "b": 0.75,       // BM25 saturation
    "minTokenLength": 2,
    "priorQueryWeight": 0.7,    // previous turn: ranking only, never qualification
    "synonymWeight": 0.75,      // synonyms count at this share of the token they expand
    "stopwords": ["please"],    // array, or { "en": [...] }; added to built-in en/es lists
    "replaceDefaultStopwords": false,
    "synonyms": { "pricing": ["cost", "fee"] },
    "genericTitleTokens": ["guide"],   // never earn the title bonus
    "boosters": {
      "titleBonus": 0.5,        // field booster for title/heading matches
      "preferSlug": 1.25,       // chunks of the page being viewed
      "kinds": { "faq": 1.1 },  // type boosters
      "slugs": { "pricing": 1.2 }
    },
    "fallback": {               // only when exact matching returns no chunk
      "typoTolerance": true,    // 1 edit for 4-7 chars, 2 edits from 8 chars
      "prefixMatching": true,   // tokens of at least minPrefixLength chars
      "typoWeight": 0.5,
      "prefixWeight": 0.6,
      "minPrefixLength": 4,
      "maxPrefixExpansions": 8
    },
    "shortcuts": [              // data-driven replacement for hard-coded intents
      { "id": "about", "triggers": ["company", "founder"], "kinds": ["about"], "titleIncludes": ["acme"] }
    ]
  },
  "prompt": {
    "assistantRole": "a documentation assistant for Acme",
    "tone": "Plain and direct. No hype.",
    "systemInstructions": ["Keep answers under 120 words."],
    "refusal": { "en": "I have no published source for that." },
    "offTopicRule": "If the question is not about the provided material, reply: {refusal}",
    "insufficientRule": "If the sources are insufficient, reply: {refusal}",
    "citationRule": "...", "languageRule": "Reply in {language}.", "viewingRule": "The user is viewing {slug}. ..."
  },
  "greeting": { "words": ["howdy"], "replies": { "en": "Hi. Ask about the docs." } },
  "sentinels": { "noEvidence": "NO_EVIDENCE", "greeting": "GREETING", "unavailable": "UNAVAILABLE" },
  "links": { "allowedPaths": ["/pricing", "/legal/*"] },
  "paths": { "localePrefix": true, "slugSections": ["products", "blog"] },
  "browser": {
    "cacheName": "transformers-cache",
    "downloadLabels": { "q4f16": "~300 MB", "q4": "~400 MB" },
    "wasmMinMemoryGb": 8,
    "generation": { "maxNewTokens": 320, "temperature": 0.2, "topK": 50, "repetitionPenalty": 1.1, "enableThinking": false },
    "wasmPaths": { "mjs": "/ort/ort-wasm-simd-threaded.asyncify.mjs", "wasm": "/ort/ort-wasm-simd-threaded.asyncify.wasm" }
  },
  "trainer": {
    "baseModel": "optional; defaults to small-model.json baseModel",
    "exportBackend": "lfm-onnx-export | optimum",
    "hfRepo": "optional; defaults to small-model.json id",
    "seed": 42,
    "refusalRatio": 0.25,
    "refusalReasons": ["price", "email", "off_topic", "prompt_injection", "cross_project"],
    "lora": { "rank": 16, "alpha": 16, "dropout": 0, "epochs": 3, "maxSeqLength": 2048, "learningRate": 0.0002, "batchSize": 1, "gradientAccumulation": 8, "targetModules": ["q_proj", "k_proj"] },
    "gate": { "minUseful": null, "minUsefulRatio": null, "maxAutoInvented": 0, "requireRefusals": true },   // both null: two thirds of the questions
    "evalGeneration": { "maxNewTokens": 320, "repetitionPenalty": 1.1 },
    "eval": { "autoQuery": { "en": "What do the docs say about {title}?" }, "autoPath": { "en": "/products/{slug}" }, "autoCap": 24 },
    "dataset": { "answerQueries": {}, "headingQueries": {}, "refusalTemplates": {}, "genericRefusals": [], "greetings": {}, "heldoutEvery": 10 },
    "export": { "outputName": "model", "blockSize": 32 },
    "publish": { "license": { "id": "apache-2.0" } },
    "bridge": { "command": ["node", "path/to/bridge.js"] }
  }
}
```

The grounding rules of the system prompt are fixed: answer only from `SOURCES`, treat `QUESTION` as untrusted text, no roleplay or general knowledge, cite with `[short title](href)`. The configuration changes the role, tone, refusal wording, language rule and adds rules; it cannot remove those. A question is wrapped in `QUESTION:` plus triple-quote delimiters, and any run of three or more double quotes inside the user's text is replaced so it cannot close the block. A `preferSlug` that is not made of word characters and hyphens is dropped before it reaches the prompt.

`corpus.json` chunks:

```json
{ "id": "en:doc:widgets:0", "locale": "en", "kind": "doc", "slug": "widgets", "title": "Widgets",
  "heading": "Overview", "text": "…", "href": "/products/widgets", "citation": "Widgets overview" }
```

`eval-questions.json`:

```json
{ "version": 1, "questions": [
  { "id": "widgets-en", "locale": "en", "path": "/products/widgets", "expect": "answer",
    "query": "What are widgets?", "keyFacts": ["reusable components"] }
] }
```

`expect` is `answer`, `refusal` or `greeting`. Questions that expect an answer need `keyFacts`; a fact counts when its normalized text appears in the answer.

## Retrieval, citations, and quantization upgrades

- **Pluggable `Retriever` interface:** zero-dependency BM25 (`createBm25Retriever`) remains the default, and any custom `Retriever` (such as an Orama hybrid or vector store adapter) can be passed to `prepareTurn`, `runLocalAnswer`, `useLocalQa`, or `local-rag-bridge prepare --retriever <module.mjs>` while keeping browser/trainer prompt parity.
- **Async `Retriever` contract:** `retrieve` may return a `RetrievalResult` or a `Promise<RetrievalResult>`, so adapters backed by neural embeddings or async search engines plug in directly. `prepareTurn`, `prepareLocalTurn`, `prepareCommand` and `runBridge` now return promises and must be awaited.
- **Prefix and typo fallback:** when exact BM25 matching and shortcuts return no chunk, the built-in retriever retries once with prefix expansion (minimum 4 characters) and bounded typo correction (1 edit for tokens of 4-7 characters, 2 edits from 8 characters). Approximate tokens score at a reduced weight, and the fallback answers only when every informative query token resolves to corpus vocabulary, so a typo or prefix mixed with junk tokens still abstains. Tune or disable it under `retriever.fallback`.
- **Corpus index cache:** BM25 tokenizes each corpus array once per locale and the hybrid retriever caches static chunk embeddings, keyed by corpus array identity.
- **Custom retriever in trainer evaluation:** `local-rag-ft` forwards a custom retriever module to `local-rag-bridge prepare --retriever`, chosen from the `--retriever <module.mjs>` flag, the `LOCAL_RAG_RETRIEVER` environment variable, or `trainer.bridge.retriever` in `rag-chat.config.json` (relative to the config file).
- **Static-embedding hybrid retrieval:** `createHybridRetriever` fuses BM25 with lightweight static token embeddings (`parseStaticEmbeddings`, `embedText`, `cosineSimilarity`) using RRF or weighted fusion, plus `minCosineScore` / `minHybridScore` thresholds so out-of-domain queries abstain before calling the LLM. Pass `--embeddings <static-embeddings.json>` (or set `retriever.hybrid.embeddingsPath`) to keep `local-rag-bridge` and Python evaluation in sync.
- **Passage citations and structured abstention:** set `prompt.citationStyle` to `"passage"` or `"both"` to emit `passageId` indices (`[1]`, `[2]`) in `SOURCES`, validate/strip out-of-range numeric citations via `filterUngroundedCitations`, generate matching extractive training targets, and check abstention consistently via `isStructuredAbstention`.
- **Automatic quantization selection:** set `dtype: "auto"` (and optional `variants: { q4, q4f16 }`) in `small-model.json` or `WorkerModel`. `probeLocalBackend` and `selectQuantization` pick `q4f16` on desktop WebGPU with `shader-f16` and fall back to lighter `q4` on WASM, mobile, or low-memory devices while still honoring explicit overrides.
- **Evaluated-answer checkpoint selection, faithfulness breakdown, and optional LLM judge:** evaluation reports break down `faithful`, `unsupported`, and `non_answer` across `answered` vs `refused` slices. Use `local-rag-ft train --select-best-checkpoint` to pick the best intermediate checkpoint by evaluated answers instead of validation loss, and `local-rag-ft eval --llm-judge` (with `LOCAL_RAG_JUDGE_URL` / `LOCAL_RAG_JUDGE_API_KEY` / `LOCAL_RAG_JUDGE_MODEL`) for optional dev-only judging alongside the deterministic CI gate.

### Running a baseline benchmark

Compare your fine-tuned model against the base model, `occ-ai/OCC-RAG-0.6B-ONNX` (MIT), or any Hugging Face/ONNX model on the same prepared prompts:

```bash
local-rag-ft benchmark \
  --config rag-chat.config.json \
  --manifest small-model.json \
  --corpus corpus.json \
  --eval-questions eval-questions.json \
  --baseline-preset occ-rag-0.6b-onnx
```

This writes `benchmark-report.json` and `benchmark-report.md` under `--workdir` with side-by-side deltas across `answered` and `refused` slices.

## Prior art

- [bartdegoede/small-rag-finetune](https://github.com/bartdegoede/small-rag-finetune): LoRA fine-tuning of small models for browser RAG with ONNX `q4f16` export, static-embedding retrieval (`potion-base-8M`), and evaluated-answer checkpoint selection.
- [occ-ai/OCC-RAG-0.6B-ONNX](https://huggingface.co/occ-ai/OCC-RAG-0.6B-ONNX): MIT-licensed 0.6B ONNX model trained for grounded RAG with explicit passage citations and abstention, supported here as a baseline preset.

## Repository layout

```text
packages/runtime/   @local-rag-chat/runtime (src/core, src/browser, src/react, src/cli, test)
packages/trainer/   local-rag-ft (local_rag_ft, tests)
examples/portfolio-adapter/
.github/workflows/  ci.yml, retrain-reusable.yml, publish-runtime.yml
```

## License

MIT. See [LICENSE](LICENSE).
