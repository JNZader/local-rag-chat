import { describe, expect, it } from 'vitest';
import { mergeQaLog } from '../src/browser/log.js';
import {
  INITIAL_LOCAL_SESSION,
  isLocalSwitchOn,
  localNotice,
  reduceLocalSession,
  shouldAnswerLocally,
} from '../src/browser/session.js';
import { ORT_ASYNCIFY_MJS, defaultWasmPaths } from '../src/browser/ort.js';

const probed = { type: 'probe-ready' as const, device: 'webgpu' as const, dtype: 'q4f16' as const, downloadLabel: '~1 GB', cached: false };
const on = (state = INITIAL_LOCAL_SESSION) => reduceLocalSession(state, { type: 'toggle-on' });

describe('local session reducer', () => {
  it('stays off until the visitor opts in', () => {
    expect(isLocalSwitchOn(INITIAL_LOCAL_SESSION)).toBe(false);
    expect(shouldAnswerLocally(INITIAL_LOCAL_SESSION)).toBe(false);
    expect(localNotice(INITIAL_LOCAL_SESSION)).toBeNull();
  });

  it('asks for confirmation before a download and loads only after it', () => {
    const confirm = reduceLocalSession(on(), probed);
    expect(confirm.phase).toBe('confirm');
    expect(confirm.downloadLabel).toBe('~1 GB');
    expect(reduceLocalSession(INITIAL_LOCAL_SESSION, { type: 'confirm' }).phase).toBe('off');
    const loading = reduceLocalSession(confirm, { type: 'confirm' });
    const progressed = reduceLocalSession(loading, { type: 'progress', progress: 40 });
    expect(progressed.progress).toBe(40);
    expect(reduceLocalSession(progressed, { type: 'progress', progress: 10 }).progress).toBe(40);
    expect(reduceLocalSession(progressed, { type: 'progress', progress: Number.NaN }).progress).toBe(40);
    expect(reduceLocalSession(progressed, { type: 'progress', progress: 500 }).progress).toBe(100);
    expect(shouldAnswerLocally(reduceLocalSession(progressed, { type: 'ready' }))).toBe(true);
  });

  it('skips confirmation when the weights are cached', () => {
    const loading = reduceLocalSession(on(), { ...probed, cached: true });
    expect(loading.phase).toBe('loading');
    expect(loading.cached).toBe(true);
  });

  it('cancels, ignores late probes and ignores events in the wrong phase', () => {
    const off = reduceLocalSession(reduceLocalSession(on(), probed), { type: 'toggle-off' });
    expect(off).toEqual(INITIAL_LOCAL_SESSION);
    expect(reduceLocalSession(off, probed).phase).toBe('off');
    expect(reduceLocalSession(on(), { type: 'ready' }).phase).toBe('probing');
    expect(reduceLocalSession(on(on()), { type: 'toggle-on' }).phase).toBe('probing');
    expect(reduceLocalSession(INITIAL_LOCAL_SESSION, { type: 'generation-error' })).toEqual(INITIAL_LOCAL_SESSION);
  });

  it('falls back after a load or generation error', () => {
    const loading = reduceLocalSession(reduceLocalSession(on(), probed), { type: 'confirm' });
    const failed = reduceLocalSession(loading, { type: 'load-error' });
    expect(failed.phase).toBe('off');
    expect(localNotice(failed)).toBe('fallback');
    const ready = reduceLocalSession(loading, { type: 'ready' });
    const broken = reduceLocalSession(ready, { type: 'generation-error' });
    expect(shouldAnswerLocally(broken)).toBe(false);
    expect(localNotice(broken)).toBe('fallback');
  });

  it('reports an unsupported browser', () => {
    const unsupported = reduceLocalSession(on(), { type: 'probe-unsupported' });
    expect(localNotice(unsupported)).toBe('unsupported');
    expect(unsupported.phase).toBe('off');
  });
});

describe('mergeQaLog', () => {
  it('appends a remote reply after local turns are dropped', () => {
    const withLocal = mergeQaLog([], ['ru', 'ra'], ['lu', 'la']);
    const after = mergeQaLog(withLocal, ['ru', 'ra', 'cu', 'ca'], []);
    expect(after.map((item) => item.id)).toEqual(['ru', 'ra', 'cu', 'ca']);
  });

  it('keeps arrival order when a local turn follows a remote reply', () => {
    const mixed = mergeQaLog(mergeQaLog([], ['u1', 'a1'], []), ['u1', 'a1'], ['u2']);
    expect(mixed.map((item) => `${item.origin}:${item.id}`)).toEqual(['remote:u1', 'remote:a1', 'local:u2']);
  });
});

describe('ort paths', () => {
  it('builds absolute urls for the copied pair', () => {
    const paths = defaultWasmPaths('https://site.test');
    expect(paths.mjs).toBe(`https://site.test/ort/${ORT_ASYNCIFY_MJS}`);
    expect(defaultWasmPaths('https://site.test', '/static/ort').wasm).toBe(
      'https://site.test/static/ort/ort-wasm-simd-threaded.asyncify.wasm'
    );
  });
});
