import type { SmallModelVariant } from '../core/types.js';

export type LocalDevice = 'webgpu' | 'wasm';
export type LocalDtype = 'q4f16' | 'q4';
export type LocalDtypePreference = LocalDtype | 'auto';

/** Model the worker loads. */
export interface WorkerModel {
  id: string;
  revision?: string;
  /** Explicit dtype override, or 'auto' (default) to follow device-capability selection. */
  dtype?: LocalDtypePreference;
  /** Optional per-quantization variant metadata carried from small-model.json. */
  variants?: Partial<Record<LocalDtype, SmallModelVariant>>;
}

export interface WorkerGeneration {
  maxNewTokens: number;
  temperature: number;
  topK: number;
  repetitionPenalty: number;
  enableThinking: boolean;
  foldSystemIntoUser?: boolean;
}
