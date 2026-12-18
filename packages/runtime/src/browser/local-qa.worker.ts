import { env, pipeline, TextStreamer } from '@huggingface/transformers';
import type { MainToWorker, WorkerToMain } from './protocol.js';
import { createWorkerController } from './worker-core.js';

/**
 * Module worker entry. Model id, revision, dtype, generation parameters and
 * optional wasm paths arrive with the `load` message, so one file serves every
 * consumer. Consumers that need their own entry can import
 * `createWorkerController` and wire it the same way.
 */
interface WorkerScope {
  postMessage(message: WorkerToMain): void;
  onmessage: ((event: MessageEvent<MainToWorker>) => void) | null;
}

const scope = globalThis as unknown as WorkerScope;

const controller = createWorkerController(
  {
    env,
    pipeline,
    createStreamer: (tokenizer, onText) =>
      new TextStreamer(tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: onText,
      }),
  },
  (message) => scope.postMessage(message)
);

scope.onmessage = (event) => {
  void controller.handle(event.data);
};
