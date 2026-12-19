# @local-rag-chat/runtime

Retrieval, grounded prompt building, link filtering and in-browser inference for small local RAG chat models. ESM only, tested with Vitest.

```bash
npm install @local-rag-chat/runtime
```

`react`, `@huggingface/transformers` and `onnxruntime-web` are optional peer dependencies. Pure TypeScript or Node consumers need none of them.

From a clone of the repository:

```bash
npm install
npm run typecheck   # tsc --noEmit
npm run build       # tsc to dist/, marks the CLI entries executable
npm test            # vitest run
```

## Entry points

| Subpath | Contents |
| --- | --- |
| `.` | `core` and `browser` |
| `./core` | `QaChunk`, `ChatConfig` and related types, `parseChatConfig`, `createTokenizer`, `createRetriever`, `buildSystemPrompt`, `buildQuestion`, `filterUngroundedLinks`, `stripThinking`, `createPathParser`, `prepareTurn` |
| `./browser` | `probeLocalBackend`, `isModelCached`, `reduceLocalSession`, `createLocalEngine`, `createWorkerController`, `runLocalAnswer`, `readSmallModelManifest`, `resolveSmallModel`, `mergeQaLog` |
| `./react` | `useLocalQa(config)` |
| `./cli` | `copyOrtWasm`, `runBridge`, `renderCommand`, `prepareCommand` (Node only) |
| `./worker` | module worker entry for Transformers.js |

## Core

```ts
import { createRetriever, prepareTurn, parseChatConfig } from '@local-rag-chat/runtime/core';

const config = parseChatConfig(JSON.parse(await readFile('rag-chat.config.json', 'utf8')));
const turn = await prepareTurn({ config, query, locale: 'en', chunks, path: '/products/widgets', parsePath });
if (turn.kind === 'canned') {
  // greeting or no evidence: turn.text is the configured sentinel, no model call
} else {
  // turn.system and turn.question go to the model; turn.chunks are the sources
}
```

* **Tokenizer.** Accent-folding, plural-`s` stemming, per-locale built-in stopword lists (`en`, `es`) plus consumer stopwords and synonyms.
* **Retriever.** BM25-style saturation with an idf term, a title/heading bonus, query-side synonyms at a discount, prior-turn tokens used for ranking only, and a core-token floor that decides which chunks qualify. Optional boosters by kind and slug; optional `shortcuts` for questions made only of trigger vocabulary.
* **Prompt builder.** Fixed grounding and anti-injection rules; configurable role, tone, refusal wording, language rule and extra instructions.
* **Link filter.** Keeps markdown links, bare URLs and `[/path]` citations only when grounded in the retrieved chunks or listed in `links.allowedPaths`; strips `javascript:`, `data:`, `vbscript:` and protocol-relative targets.

## Browser

`runLocalAnswer({ engine, config, loadChunks, parsePath, query, priorQuery, locale, path, onToken })` does retrieval and prompt building on the main thread, sends the grounded prompt to the engine, removes thinking traces and ungrounded links, and throws on an empty answer so the caller can fall back.

`createLocalEngine({ model, generation?, wasmPaths?, createWorker? })` wraps a worker with load and generation timeouts. See the repository README for worker factories under Next.js and Vite.

`resolveSmallModel(manifest, { fallback })` keeps the fallback model active while the manifest is unpublished (`publishedAt: null`) and switches to the manifest once `local-rag-ft bump` has written a revision.

## React

```tsx
import { useLocalQa } from '@local-rag-chat/runtime/react';

const local = useLocalQa({ chat: config, model: { id, revision }, loadChunks, parsePath, createWorker });
// local.toggle(), local.confirm(), local.cancel(), await local.ask(query, { locale, path, priorQuery })
// local.session, local.turns, local.pending, local.notice
```

`ask` resolves to `'handled'` or `'fallback'`; on `'fallback'` the caller answers through its own backend. The engine module is imported only after the visitor confirms the download, or immediately when the weights are already in the Cache API.

## CLI

`local-rag-bridge render|prepare` (see the repository README) and `local-rag-copy-ort-wasm [--root <dir>] [--out <dir>]`.

## Tests

`test/` covers the core modules, browser modules (with fake workers and a fake Transformers.js), the React hook in a happy-dom environment, the bridge commands in-process, and the compiled `dist/cli/bridge.js` through `child_process`. The compiled-CLI test builds `dist` first when it is missing.

## Pluggable retrieval, hybrid embeddings, citations & auto quantization

- **Pluggable `Retriever`:** pass a custom `Retriever` to `prepareTurn`, `runLocalAnswer`, `useLocalQa`, `prepareCommand`, or `local-rag-bridge prepare --retriever <module.mjs>`. Built-in BM25 is available via `createBm25Retriever` / `createRetriever`. `retrieve` may return a `RetrievalResult` or a `Promise<RetrievalResult>`; `prepareTurn`, `prepareLocalTurn`, `prepareCommand` and `runBridge` are async and await it.
- **Prefix and typo fallback:** when exact BM25 matching (and shortcuts) return no chunk, the built-in retriever retries once with prefix expansion (tokens of at least 4 characters) and bounded typo correction (optimal string alignment distance: 1 edit for 4-7 character tokens, 2 edits from 8 characters, none below 4). Corrected tokens score at a reduced weight (`prefixWeight` 0.6, `typoWeight` 0.5), and a fallback result is kept only when every informative query token resolves to corpus vocabulary and the chunk contains all of them, so queries mixing a typo or prefix with junk tokens still abstain. Configure or disable it with `retriever.fallback` (`typoTolerance`, `prefixMatching`, `typoWeight`, `prefixWeight`, `minPrefixLength`, `maxPrefixExpansions`). Results produced this way carry `fallback: 'prefix' | 'typo' | 'mixed'`.
- **Corpus index cache:** the BM25 retriever caches the tokenized index per corpus array and locale (`WeakMap`), and the hybrid retriever caches static chunk embeddings the same way, so repeated questions do not re-tokenize the corpus. Treat chunk objects as immutable once searched; pass a new array to rebuild.
- **Short multi-turn follow-up qualification:** `isShortFollowUp` lets `priorQuery` tokens participate in chunk qualification (and in hybrid query embeddings) only when the current question has 0 content tokens, is a 1-token interrogative follow-up, or carries an EN/ES anaphora/continuation marker (`y`, `eso`, `and`, `it`, `that`, `what about`, etc.). Standalone topic shifts still abstain.
- **Per-slug diversity cap (`retriever.maxPerSlug`):** defaults to `2` (pass `0` to disable) across both BM25 and hybrid retrievers, preventing a single multi-section slug from filling all `topK` slots while backfilling remaining slots on single-slug pages.
- **Phrase, proximity & title co-occurrence boosts:** `retriever.boosters.phraseBoost` (default `0.35`) boosts qualified chunks where consecutive query tokens appear adjacent or within 2 positions, and `titleCooccurrenceBoost` (default `0.25`) boosts chunks with 2+ query tokens in `title`/`heading`, without bypassing `coreTokenFloor`.
- **Hybrid BM25 + static embeddings:** `createHybridRetriever(config, parseStaticEmbeddings(json), options)` combines BM25 with static token-vector cosine similarity (RRF or weighted fusion), `minCosineScore` / `minHybridScore`, and semantic-only guards `minSemanticOnlyCosine` and `semanticLexicalFloor` to avoid cross-locale false positives. `local-rag-bridge prepare` accepts `retrieverOverrides` and multi-run `runs` payloads for fast parameter sweeps.
- **Passage citations:** enable `prompt.citationStyle: 'passage' | 'both'` to attach `passageId` to `SOURCES`, filter out-of-range `[N]` citations with `filterUngroundedCitations`, check sentence-level lexical/numeric grounding with `checkCitationGrounding`, and check abstention with `isStructuredAbstention`.
- **Auto quantization:** `selectQuantization` and `probeLocalBackend` choose `q4f16` on desktop WebGPU (`shader-f16`) and `q4` on WASM, mobile, or low-memory devices when `dtype: 'auto'` is set, with explicit overrides still supported.
