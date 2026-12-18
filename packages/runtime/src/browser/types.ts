export type LocalDevice = 'webgpu' | 'wasm';
export type LocalDtype = 'q4f16' | 'q4';
export type LocalDtypePreference = LocalDtype | 'auto';

/** Model the worker loads. */
export interface WorkerModel {
  id: string;
  revision?: string;
  /** Explicit dtype override, or 'auto' (default) to follow device-capability selection. */
  dtype?: LocalDtypePreference;
}

export interface WorkerGeneration {
  maxNewTokens: number;
  temperature: number;
  topK: number;
  repetitionPenalty: number;
  enableThinking: boolean;
}
