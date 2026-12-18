import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { copyOrtWasm } from '../src/browser/copy-ort-wasm.js';
import { ORT_ASYNCIFY_MJS, ORT_ASYNCIFY_WASM } from '../src/browser/ort.js';

let root: string;

function fakeOrt(files: string[]) {
  const pkg = join(root, 'node_modules', 'onnxruntime-web');
  mkdirSync(join(pkg, 'dist'), { recursive: true });
  writeFileSync(join(pkg, 'package.json'), JSON.stringify({ name: 'onnxruntime-web', version: '0.0.0', exports: { './webgpu': './dist/ort.webgpu.min.js' } }));
  writeFileSync(join(pkg, 'dist', 'ort.webgpu.min.js'), '');
  for (const name of files) writeFileSync(join(pkg, 'dist', name), `content-of-${name}`);
}

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'lrc-ort-'));
  writeFileSync(join(root, 'package.json'), '{"name":"consumer"}');
});
afterEach(() => rmSync(root, { recursive: true, force: true }));

describe('copyOrtWasm', () => {
  it('copies the asyncify pair into public/ort and skips unchanged files', () => {
    fakeOrt([ORT_ASYNCIFY_MJS, ORT_ASYNCIFY_WASM]);
    const first = copyOrtWasm({ root });
    expect(first).toHaveLength(2);
    expect(readFileSync(join(root, 'public', 'ort', ORT_ASYNCIFY_MJS), 'utf8')).toBe(`content-of-${ORT_ASYNCIFY_MJS}`);
    expect(copyOrtWasm({ root })).toEqual([]);
  });

  it('accepts a root string and a custom output directory', () => {
    fakeOrt([ORT_ASYNCIFY_MJS, ORT_ASYNCIFY_WASM]);
    copyOrtWasm({ root, outDir: 'static/ort' });
    expect(existsSync(join(root, 'static', 'ort', ORT_ASYNCIFY_WASM))).toBe(true);
    expect(copyOrtWasm(root)).toHaveLength(2);
  });

  it('fails clearly when a runtime file is missing', () => {
    fakeOrt([ORT_ASYNCIFY_MJS]);
    expect(() => copyOrtWasm({ root })).toThrow(/Missing ONNX Runtime file/);
  });
});
