import type { LocalDevice, LocalDtype, WorkerGeneration, WorkerModel } from './types.js';

export interface WasmPathsMessage {
  mjs: string;
  wasm: string;
}

export type MainToWorker =
  | {
      type: 'load';
      requestId?: number;
      device: LocalDevice;
      dtype: LocalDtype;
      model: WorkerModel;
      generation: WorkerGeneration;
      wasmPaths?: WasmPathsMessage;
    }
  | { type: 'generate'; requestId?: number; system: string; question: string };

export type WorkerToMain =
  | { type: 'progress'; requestId?: number; progress: number }
  | { type: 'ready'; requestId?: number }
  | { type: 'token'; requestId?: number; text: string }
  | { type: 'done'; requestId?: number; text: string }
  | { type: 'error'; requestId?: number; message: string };

export function workerErrorMessage(error: unknown): string {
  if (error instanceof Error && error.message) return error.message.slice(0, 300);
  return 'local model failed';
}
