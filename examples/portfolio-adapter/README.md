# Portfolio adapter

A complete consumer configuration for a personal portfolio site with Spanish and English pages. It shows where each piece of the site maps onto the generic schema.

| File | Role |
| --- | --- |
| `rag-chat.config.json` | locales, retriever tuning, prompt wording, sentinels, URL conventions, browser model settings, trainer settings |
| `eval-questions.json` | twelve fixed questions (six answers, five refusals, one greeting) in the generic schema |
| `small-model.json` | the staged small model: base `LiquidAI/LFM2.5-350M`, export backend `lfm-onnx-export`, not yet published |
| `corpus.sample.json` | twelve sample chunks for smoke tests; a real consumer generates `corpus.json` from its own content |
| `models/` | five local-GPU comparison presets (`optimum` export, architecture-specific LoRA targets) |
| `LOCAL_GPU.md` | manual CUDA runbook for those presets |
| `run-local-gpu.sh` | helper that dumps the portfolio corpus and runs one preset end to end |

## Mapping

| Site concern | Where it lives now |
| --- | --- |
| Spanish and English pages, Spanish default | `locales` |
| `/proyectos/<slug>` and `/blog/<slug>` set the page being viewed; `/en/...` is the English prefix | `paths.slugSections`, `paths.localePrefix` |
| "Where did you study?" answered with the formal degree | `retriever.shortcuts[0]` (kind `education`, title containing `universidad` or `university`) |
| Query synonyms (`ia`/`ai`, `stack`, `formacion`, ...) | `retriever.synonyms` |
| `platform` appears in several titles and must not pick one | `retriever.genericTitleTokens` |
| Refusal sentence, tone, "no invented repositories" | `prompt.refusal`, `prompt.tone`, `prompt.offTopicRule`, `prompt.insufficientRule` |
| Sentinels the page maps to its own copy | `sentinels` |
| Download labels, generation parameters, same-origin ONNX Runtime files | `browser` |
| Gate floor of 8 useful answers | `trainer.gate.minUseful` |
| Corpus built from CMS content, README text and resume JSON | the consumer's `corpus_command`, which writes `corpus.json` |

## Integrating a consumer app

1. **Produce the corpus.** Write a script that turns your content into `corpus.json` (`{ "chunks": [...] }`; the chunk fields are in the repository README). Keep it in your repo; the retrain workflow calls it through `corpus_command`.
2. **Add the config.** Copy `rag-chat.config.json`, then edit locales, synonyms, refusal text and sentinels for your site. Remove the `shortcuts` entry if you have no equivalent.
3. **Load it in the browser.**

   ```ts
   import { createPathParser, parseChatConfig } from '@local-rag-chat/runtime/core';
   import { readSmallModelManifest, resolveSmallModel } from '@local-rag-chat/runtime/browser';
   import { useLocalQa } from '@local-rag-chat/runtime/react';
   import chatConfig from './rag-chat.config.json';
   import smallModel from './small-model.json';
   import corpus from './corpus.json';

   const config = parseChatConfig(chatConfig);
   const model = resolveSmallModel(readSmallModelManifest(smallModel), {
     fallback: { id: 'onnx-community/your-current-model-ONNX', dtype: 'q4f16' },
   });
   const parsePath = createPathParser({
     locales: config.locales.supported,
     defaultLocale: config.locales.default,
     ...config.paths,
   });

   const local = useLocalQa({
     chat: config,
     model,
     parsePath,
     loadChunks: async (locale) => corpus.chunks.filter((chunk) => chunk.locale === locale),
     createWorker: () => new Worker(new URL('./qa.worker.ts', import.meta.url)),
   });
   ```

   While `publishedAt` is `null` the fallback stays active; after `local-rag-ft bump` writes a revision, `resolveSmallModel` returns the manifest model.
4. **Serve ONNX Runtime from your origin** (optional): run `npx local-rag-copy-ort-wasm` and keep `browser.wasmPaths` in the config.
5. **Check retrieval from the shell.**

   ```bash
   echo '{"items":[{"id":"q","query":"¿Dónde estudiaste?","locale":"es","path":"/cv"}]}' \
     | local-rag-bridge prepare --config rag-chat.config.json --corpus corpus.sample.json
   ```

6. **Retrain from CI.** Call `retrain-reusable.yml` from a workflow in your repository, with `corpus_command`, `hf_repo` and the `HF_TOKEN` secret. The default `python_extras` include `optimum`.
7. **Compare other base models on a local GPU.** Follow [LOCAL_GPU.md](LOCAL_GPU.md) and the presets under `models/`.

The `portfolio-adapter` tests in `packages/trainer/tests/test_example_adapter.py` run these files through the real bridge.
