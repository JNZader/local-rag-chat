import type { LocalDevice, LocalDtype } from './types.js';

export interface LocalEngine {
  load(options: {
    device: LocalDevice;
    dtype: LocalDtype;
    onProgress: (progress: number) => void;
  }): Promise<void>;
  generate(options: {
    system: string;
    question: string;
    onToken: (text: string) => void;
  }): Promise<string>;
  dispose(): void;
}

/** What `runLocalAnswer` needs from an engine. */
export type LocalGenerator = Pick<LocalEngine, 'generate'>;
