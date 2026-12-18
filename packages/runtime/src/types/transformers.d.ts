/**
 * Minimal surface of @huggingface/transformers used by the worker. The
 * package is an optional peer dependency, so its types are declared here
 * instead of being required at build time.
 */
declare module '@huggingface/transformers' {
  export interface ProgressInfo {
    status: string;
    progress?: number;
  }
  export const env: {
    allowLocalModels: boolean;
    allowRemoteModels: boolean;
    useBrowserCache: boolean;
    backends: {
      onnx: {
        wasm?: {
          numThreads: number;
          wasmPaths: unknown;
        };
      };
    };
  };
  export class TextStreamer {
    constructor(
      tokenizer: unknown,
      options: {
        skip_prompt?: boolean;
        skip_special_tokens?: boolean;
        callback_function?: (text: string) => void;
      }
    );
  }
  export function pipeline(
    task: string,
    model: string,
    options: Record<string, unknown>
  ): Promise<unknown>;
}
