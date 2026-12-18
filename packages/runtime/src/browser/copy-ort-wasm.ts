import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readFileSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { ORT_ASYNCIFY_MJS, ORT_ASYNCIFY_WASM } from './ort.js';

const FILES = [ORT_ASYNCIFY_MJS, ORT_ASYNCIFY_WASM] as const;

export interface CopyOrtOptions {
  /** Project root that depends on `onnxruntime-web`. Defaults to the cwd. */
  root?: string;
  /** Output directory relative to `root`. Defaults to `public/ort`. */
  outDir?: string;
}

/**
 * Copy the ORT wasm factory next to the site so the Content-Security-Policy
 * does not need a CDN. Node only; import it from `@local-rag-chat/runtime/cli`.
 * Returns the files that were written (already identical files are skipped).
 */
export function copyOrtWasm(options: CopyOrtOptions | string = {}): string[] {
  const resolved = typeof options === 'string' ? { root: options } : options;
  const root = resolved.root ?? process.cwd();
  const require = createRequire(path.join(root, 'package.json'));
  const distDir = path.dirname(require.resolve('onnxruntime-web/webgpu'));
  const target = path.resolve(root, resolved.outDir ?? path.join('public', 'ort'));
  mkdirSync(target, { recursive: true });

  const written: string[] = [];
  for (const name of FILES) {
    const from = path.join(distDir, name);
    const to = path.join(target, name);
    if (!existsSync(from)) {
      throw new Error(`Missing ONNX Runtime file: ${from}`);
    }
    if (existsSync(to) && statSync(from).size === statSync(to).size) {
      const fromHash = createHash('sha256').update(readFileSync(from)).digest('hex');
      const toHash = createHash('sha256').update(readFileSync(to)).digest('hex');
      if (fromHash === toHash) continue;
    }
    copyFileSync(from, to);
    written.push(to);
  }
  return written;
}
