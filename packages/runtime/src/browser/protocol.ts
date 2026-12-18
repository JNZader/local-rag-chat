import type { LocalDevice, LocalDtype, WorkerGeneration, WorkerModel } from './types.js';

export interface WasmPathsMessage {
  mjs: string;
  wasm: string;
}

export type MainToWorker =
  | {
      type: 'load';
      device: LocalDevice;
      dtype: LocalDtype;
      model: WorkerModel;
      generation: WorkerGeneration;
      wasmPaths?: WasmPathsMessage;
    }
  | { type: 'generate'; system: string; question: string };

export type WorkerToMain =
  | { type: 'progress'; progress: number }
  | { type: 'ready' }
  | { type: 'token'; text: string }
  | { type: 'done'; text: string }
  | { type: 'error'; message: string };

export function workerErrorMessage(error: unknown): string {
  if (error instanceof Error && error.message) return error.message.slice(0, 300);
  return 'local model failed';
}
