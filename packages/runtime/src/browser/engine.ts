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
  id: number;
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
  let nextRequestId = 1;

  let pendingLoad:
    | (Pending<void> & { promise: Promise<void>; progressListeners: Array<(progress: number) => void> })
    | null = null;
  let pendingGenerate: (Pending<string> & { onToken: (text: string) => void }) | null = null;

  function failLoad(error: Error) {
    const load = pendingLoad;
    pendingLoad = null;
    if (load) {
      clearTimeout(load.timer);
      load.reject(error);
    }
  }

  function failGenerate(error: Error) {
    const generate = pendingGenerate;
    pendingGenerate = null;
    if (generate) {
      clearTimeout(generate.timer);
      generate.reject(error);
    }
  }

  function failAll(error: Error) {
    failLoad(error);
    failGenerate(error);
  }

  worker.onmessage = (event: MessageEvent<WorkerToMain>) => {
    const data = event.data;
    if (data.type === 'progress') {
      if (!pendingLoad) return;
      if (data.requestId !== undefined && data.requestId !== pendingLoad.id) return;
      for (const listener of pendingLoad.progressListeners) {
        listener(data.progress);
      }
      return;
    }
    if (data.type === 'ready' && pendingLoad) {
      if (data.requestId !== undefined && data.requestId !== pendingLoad.id) return;
      clearTimeout(pendingLoad.timer);
      const resolve = pendingLoad.resolve;
      pendingLoad = null;
      resolve();
      return;
    }
    if (data.type === 'token') {
      if (!pendingGenerate) return;
      if (data.requestId !== undefined && data.requestId !== pendingGenerate.id) return;
      pendingGenerate.onToken(data.text);
      return;
    }
    if (data.type === 'done' && pendingGenerate) {
      if (data.requestId !== undefined && data.requestId !== pendingGenerate.id) return;
      clearTimeout(pendingGenerate.timer);
      const resolve = pendingGenerate.resolve;
      pendingGenerate = null;
      resolve(data.text);
      return;
    }
    if (data.type === 'error') {
      const err = new Error(data.message);
      if (data.requestId !== undefined) {
        if (pendingLoad?.id === data.requestId) failLoad(err);
        if (pendingGenerate?.id === data.requestId) failGenerate(err);
      } else {
        failAll(err);
      }
    }
  };

  worker.onerror = () => {
    failAll(new Error('local worker failed'));
  };

  function send(message: MainToWorker) {
    worker.postMessage(message);
  }

  return {
    load({ device, dtype, onProgress }) {
      if (settled) return Promise.reject(new Error('local engine disposed'));
      if (pendingLoad) {
        pendingLoad.progressListeners.push(onProgress);
        return pendingLoad.promise;
      }
      const id = nextRequestId++;
      let resolveRef!: () => void;
      let rejectRef!: (error: Error) => void;
      const promise = new Promise<void>((resolve, reject) => {
        resolveRef = resolve;
        rejectRef = reject;
      });
      const timer = setTimeout(() => {
        if (pendingLoad?.id === id) {
          failLoad(new Error('local model load timed out'));
        }
      }, loadTimeout);
      pendingLoad = {
        id,
        promise,
        resolve: resolveRef,
        reject: rejectRef,
        progressListeners: [onProgress],
        timer,
      };
      try {
        send({
          type: 'load',
          requestId: id,
          device,
          dtype,
          model: options.model,
          generation,
          wasmPaths: options.wasmPaths,
        });
      } catch (error) {
        failLoad(error instanceof Error ? error : new Error(String(error)));
      }
      return promise;
    },
    generate({ system, question, onToken }) {
      if (settled) return Promise.reject(new Error('local engine disposed'));
      if (pendingGenerate) {
        return Promise.reject(new Error('local generation already in progress'));
      }
      const id = nextRequestId++;
      return new Promise<string>((resolve, reject) => {
        const timer = setTimeout(() => {
          if (pendingGenerate?.id === id) {
            failGenerate(new Error('local generation timed out'));
          }
        }, generateTimeout);
        pendingGenerate = { id, resolve, reject, onToken, timer };
        try {
          send({ type: 'generate', requestId: id, system, question });
        } catch (error) {
          failGenerate(error instanceof Error ? error : new Error(String(error)));
        }
      });
    },
    dispose() {
      if (settled) return;
      settled = true;
      failAll(new Error('local engine disposed'));
      worker.terminate();
    },
  };
}
