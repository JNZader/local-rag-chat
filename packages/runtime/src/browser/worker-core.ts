import { extractAssistantText } from '../core/assistant-text.js';
import type { MainToWorker, WorkerToMain } from './protocol.js';
import { workerErrorMessage } from './protocol.js';
import type { WorkerGeneration } from './types.js';

/**
 * Everything the worker needs from Transformers.js, injected so the message
 * handling can be exercised without the library or a browser.
 */
export interface TransformersLike {
  env: {
    allowLocalModels: boolean;
    allowRemoteModels: boolean;
    useBrowserCache: boolean;
    backends: {
      onnx: { wasm?: { numThreads: number; wasmPaths: unknown } };
    };
  };
  pipeline(task: string, model: string, options: Record<string, unknown>): Promise<unknown>;
  createStreamer(
    tokenizer: unknown,
    onText: (text: string) => void
  ): unknown;
}

interface LocalPipeline {
  tokenizer: unknown;
  (
    messages: Array<{ role: 'system' | 'user'; content: string }>,
    options: Record<string, unknown>
  ): Promise<unknown>;
}

export interface WorkerController {
  handle(message: MainToWorker): Promise<void>;
}

/**
 * Message handler for the inference worker. `post` sends a message back to
 * the main thread; errors are reported as `error` messages, never thrown.
 */
export function createWorkerController(
  lib: TransformersLike,
  post: (message: WorkerToMain) => void
): WorkerController {
  let generator: LocalPipeline | null = null;
  let generation: WorkerGeneration | null = null;

  async function load(message: Extract<MainToWorker, { type: 'load' }>) {
    const { env } = lib;
    env.allowLocalModels = false;
    env.allowRemoteModels = true;
    env.useBrowserCache = true;
    const wasm = env.backends.onnx.wasm;
    if (wasm) {
      // Multi-thread WASM needs cross-origin isolation, so stay on one thread.
      wasm.numThreads = 1;
      if (message.wasmPaths) wasm.wasmPaths = message.wasmPaths;
    }
    generation = message.generation;
    const options: Record<string, unknown> = {
      device: message.device,
      dtype: message.model.dtype && message.model.dtype !== 'auto' ? message.model.dtype : message.dtype,
      progress_callback: (info: { status: string; progress?: number }) => {
        if (info.status !== 'progress_total') return;
        post({
          type: 'progress',
          ...(message.requestId !== undefined ? { requestId: message.requestId } : {}),
          progress: Math.round(info.progress ?? 0),
        });
      },
    };
    if (message.model.revision) options.revision = message.model.revision;
    generator = (await lib.pipeline('text-generation', message.model.id, options)) as LocalPipeline;
    post({ type: 'ready', ...(message.requestId !== undefined ? { requestId: message.requestId } : {}) });
  }

  async function generate(system: string, question: string, requestId?: number) {
    if (!generator || !generation) throw new Error('local model is not loaded');
    const active = generator;
    const params = generation;
    let streamed = '';
    const streamer = lib.createStreamer(active.tokenizer, (text) => {
      if (!text) return;
      streamed += text;
      post({ type: 'token', ...(requestId !== undefined ? { requestId } : {}), text });
    });
    const doSample = params.temperature > 0;
    const generateOptions: Record<string, unknown> = {
      max_new_tokens: params.maxNewTokens,
      do_sample: doSample,
      top_k: params.topK,
      repetition_penalty: params.repetitionPenalty,
      tokenizer_encode_kwargs: { enable_thinking: params.enableThinking },
      streamer,
    };
    if (doSample) generateOptions.temperature = params.temperature;
    const messages = params.foldSystemIntoUser
      ? [{ role: 'user' as const, content: system.trim() ? `${system.trim()}\n\n${question}` : question }]
      : [
          { role: 'system' as const, content: system },
          { role: 'user' as const, content: question },
        ];
    const output = await active(messages, generateOptions);
    const text = extractAssistantText(output) || streamed.trim();
    if (!text) throw new Error('empty local answer');
    post({ type: 'done', ...(requestId !== undefined ? { requestId } : {}), text });
  }

  let tail: Promise<void> = Promise.resolve();

  return {
    handle(message) {
      const next = tail.then(async () => {
        try {
          if (message.type === 'load') await load(message);
          else await generate(message.system, message.question, message.requestId);
        } catch (error) {
          post({
            type: 'error',
            ...(message.requestId !== undefined ? { requestId: message.requestId } : {}),
            message: workerErrorMessage(error),
          });
        }
      });
      tail = next.catch(() => {});
      return next;
    },
  };
}
