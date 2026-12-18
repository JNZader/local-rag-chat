/**
 * Same-origin ONNX Runtime glue copied from `onnxruntime-web` at build time,
 * so Transformers.js does not fetch it from a CDN. The WebGPU build of ORT
 * loads the asyncify pair.
 */
export const ORT_PUBLIC_PATH = '/ort/';
export const ORT_ASYNCIFY_MJS = 'ort-wasm-simd-threaded.asyncify.mjs';
export const ORT_ASYNCIFY_WASM = 'ort-wasm-simd-threaded.asyncify.wasm';

export interface WasmPaths {
  mjs: string;
  wasm: string;
}

/** Absolute URLs for the copied pair, rooted at `origin` and `publicPath`. */
export function defaultWasmPaths(origin: string, publicPath: string = ORT_PUBLIC_PATH): WasmPaths {
  const base = publicPath.endsWith('/') ? publicPath : `${publicPath}/`;
  return {
    mjs: `${origin}${base}${ORT_ASYNCIFY_MJS}`,
    wasm: `${origin}${base}${ORT_ASYNCIFY_WASM}`,
  };
}
