import { readdirSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import * as browser from '../src/browser/index.js';
import * as core from '../src/core/index.js';
import * as root from '../src/index.js';
import * as react from '../src/react/index.js';
import * as cli from '../src/cli/index.js';

const pkg = JSON.parse(readFileSync(join(dirname(fileURLToPath(import.meta.url)), '..', 'package.json'), 'utf8'));

describe('package surface', () => {
  it('declares the subpath exports and the bridge binary', () => {
    expect(Object.keys(pkg.exports)).toEqual(expect.arrayContaining(['.', './core', './browser', './react', './cli']));
    expect(pkg.bin['local-rag-bridge']).toBe('./dist/cli/bridge.js');
    expect(pkg.peerDependenciesMeta.react.optional).toBe(true);
  });

  it('exposes core and browser from the root, and keeps node-only code out of both', () => {
    expect(root.createRetriever).toBe(core.createRetriever);
    expect(root.runLocalAnswer).toBe(browser.runLocalAnswer);
    expect('copyOrtWasm' in root).toBe(false);
    expect('copyOrtWasm' in browser).toBe(false);
    expect(typeof cli.copyOrtWasm).toBe('function');
    expect(typeof react.useLocalQa).toBe('function');
  });

  it('does not import react from core, browser or cli sources', () => {
    const src = join(dirname(fileURLToPath(import.meta.url)), '..', 'src');
    for (const dir of ['core', 'browser', 'cli']) {
      for (const file of readdirSync(join(src, dir))) {
        if (!file.endsWith('.ts')) continue;
        const text = readFileSync(join(src, dir, file), 'utf8');
        expect(text, `${dir}/${file}`).not.toMatch(/from ['"]react/);
      }
    }
  });
});
