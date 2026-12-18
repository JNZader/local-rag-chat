#!/usr/bin/env node
import { copyOrtWasm } from '../browser/copy-ort-wasm.js';

const args = process.argv.slice(2);
const outIndex = args.indexOf('--out');
const rootIndex = args.indexOf('--root');
try {
  const written = copyOrtWasm({
    root: rootIndex >= 0 ? args[rootIndex + 1] : undefined,
    outDir: outIndex >= 0 ? args[outIndex + 1] : undefined,
  });
  console.log(written.length === 0 ? 'ort wasm already up to date' : written.join('\n'));
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
}
