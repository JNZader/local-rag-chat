export type LocalDevice = 'webgpu' | 'wasm';
export type LocalDtype = 'q4f16' | 'q4';

/** Model the worker loads. */
export interface WorkerModel {
  id: string;
  revision?: string;
  /** Overrides the dtype sent with `load` when set. */
  dtype?: LocalDtype;
}

export interface WorkerGeneration {
  maxNewTokens: number;
  temperature: number;
  topK: number;
  repetitionPenalty: number;
  enableThinking: boolean;
}
