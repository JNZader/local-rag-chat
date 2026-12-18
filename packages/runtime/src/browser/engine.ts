import { DEFAULT_GENERATION } from '../core/defaults.js';
import type { LocalEngine } from './contract.js';
import type { MainToWorker, WasmPathsMessage, WorkerToMain } from './protocol.js';
import type { WorkerGeneration, WorkerModel } from './types.js';

export type { LocalEngine };

export interface EngineOptions {
  /** Model the worker loads. */
  model: WorkerModel;
  generation?: Partial<WorkerGeneration>;
  wasmPaths?: WasmPathsMessage;
  /**
   * Builds the worker. Use `() => new Worker(new URL('./w.ts', import.meta.url))`
   * for Next.js classic workers, or `{ type: 'module' }` for Vite. The default
   * loads the module worker shipped with this package.
   */
  createWorker?: () => Worker;
  loadTimeoutMs?: number;
  generateTimeoutMs?: number;
}

const LOAD_TIMEOUT_MS = 10 * 60 * 1000;
const GENERATE_TIMEOUT_MS = 3 * 60 * 1000;

/** Module worker bundled in `dist`. Bundlers that rewrite worker URLs pick it up. */
export function defaultCreateWorker(): Worker {
  return new Worker(new URL('./local-qa.worker.js', import.meta.url), { type: 'module' });
}

interface Pending<T> {
  resolve: (value: T) => void;
  reject: (error: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

/**
 * The worker module (and Transformers.js) is only pulled in when this
 * function runs. Keep the call site a dynamic import.
 */
export function createLocalEngine(options: EngineOptions): LocalEngine {
  const worker = (options.createWorker ?? defaultCreateWorker)();
  const generation: WorkerGeneration = { ...DEFAULT_GENERATION, ...options.generation };
  const loadTimeout = options.loadTimeoutMs ?? LOAD_TIMEOUT_MS;
  const generateTimeout = options.generateTimeoutMs ?? GENERATE_TIMEOUT_MS;
  let settled = false;

  let pendingLoad: (Pending<void> & { onProgress: (progress: number) => void }) | null = null;
  let pendingGenerate: (Pending<string> & { onToken: (text: string) => void }) | null = null;

  function fail(error: Error) {
    const load = pendingLoad;
    const generate = pendingGenerate;
    pendingLoad = null;
    pendingGenerate = null;
    if (load) {
      clearTimeout(load.timer);
      load.reject(error);
    }
    if (generate) {
      clearTimeout(generate.timer);
      generate.reject(error);
    }
  }

  worker.onmessage = (event: MessageEvent<WorkerToMain>) => {
    const data = event.data;
    if (data.type === 'progress') {
      pendingLoad?.onProgress(data.progress);
      return;
    }
    if (data.type === 'ready' && pendingLoad) {
      clearTimeout(pendingLoad.timer);
      const resolve = pendingLoad.resolve;
      pendingLoad = null;
      resolve();
      return;
    }
    if (data.type === 'token') {
      pendingGenerate?.onToken(data.text);
      return;
    }
    if (data.type === 'done' && pendingGenerate) {
      clearTimeout(pendingGenerate.timer);
      const resolve = pendingGenerate.resolve;
      pendingGenerate = null;
      resolve(data.text);
      return;
    }
    if (data.type === 'error') {
      fail(new Error(data.message));
    }
  };

  worker.onerror = () => {
    fail(new Error('local worker failed'));
  };

  function send(message: MainToWorker) {
    worker.postMessage(message);
  }

  return {
    load({ device, dtype, onProgress }) {
      if (settled) return Promise.reject(new Error('local engine disposed'));
      return new Promise<void>((resolve, reject) => {
        const timer = setTimeout(() => {
          fail(new Error('local model load timed out'));
        }, loadTimeout);
        pendingLoad = { resolve, reject, onProgress, timer };
        send({
          type: 'load',
          device,
          dtype,
          model: options.model,
          generation,
          wasmPaths: options.wasmPaths,
        });
      });
    },
    generate({ system, question, onToken }) {
      if (settled) return Promise.reject(new Error('local engine disposed'));
      return new Promise<string>((resolve, reject) => {
        const timer = setTimeout(() => {
          fail(new Error('local generation timed out'));
        }, generateTimeout);
        pendingGenerate = { resolve, reject, onToken, timer };
        send({ type: 'generate', system, question });
      });
    },
    dispose() {
      if (settled) return;
      settled = true;
      fail(new Error('local engine disposed'));
      worker.terminate();
    },
  };
}
