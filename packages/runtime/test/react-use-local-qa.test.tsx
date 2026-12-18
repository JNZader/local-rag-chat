// @vitest-environment happy-dom
import { act, createElement, type ReactElement } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import type { LocalEngine } from '../src/browser/contract.js';
import { createPathParser } from '../src/core/path.js';
import { type UseLocalQaConfig, useLocalQa } from '../src/react/use-local-qa.js';
import { config, corpus } from './helpers.js';

type Api = ReturnType<typeof useLocalQa>;

beforeAll(() => {
  (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
});

let root: Root | null = null;
afterEach(() => {
  if (root) act(() => root?.unmount());
  root = null;
});

function mount(overrides: Partial<UseLocalQaConfig>) {
  const latest: { api: Api | null } = { api: null };
  function Probe(): ReactElement | null {
    latest.api = useLocalQa({
      chat: config,
      model: { id: 'org/m' },
      loadChunks: () => corpus,
      parsePath: createPathParser({ locales: ['en', 'es'], defaultLocale: 'en', slugSections: ['products'] }),
      probe: async () => ({ supported: true, device: 'webgpu', dtype: 'q4f16', downloadLabel: '~300 MB' }),
      isCached: async () => false,
      ...overrides,
    });
    return null;
  }
  root = createRoot(document.createElement('div'));
  act(() => root?.render(createElement(Probe)));
  return { get api() { return latest.api as Api; } };
}

function fakeEngine(answer = 'Widgets are components.') {
  const engine = {
    load: vi.fn(async (options: { onProgress: (p: number) => void }) => { options.onProgress(55); }),
    generate: vi.fn(async (options: { onToken: (t: string) => void }) => { options.onToken('Wid'); return answer; }),
    dispose: vi.fn(),
  };
  return engine satisfies LocalEngine;
}

const flush = () => act(async () => { await new Promise((resolve) => setTimeout(resolve, 0)); });

async function bringUp(hook: ReturnType<typeof mount>) {
  await act(async () => hook.api.toggle());
  await flush();
  expect(hook.api.session.phase).toBe('confirm');
  await act(async () => hook.api.confirm());
  await flush();
}

describe('useLocalQa', () => {
  it('walks probing, confirmation, loading and ready, passing the model to the engine factory', async () => {
    const engine = fakeEngine();
    const createEngine = vi.fn(() => engine);
    const createWorker = vi.fn();
    const hook = mount({ createEngine, createWorker: createWorker as never, wasmPaths: { mjs: '/m', wasm: '/w' } });
    expect(hook.api.switchOn).toBe(false);
    await bringUp(hook);
    expect(hook.api.session.phase).toBe('ready');
    expect(hook.api.session.downloadLabel).toBe('~300 MB');
    expect(createEngine).toHaveBeenCalledWith(expect.objectContaining({ model: { id: 'org/m' }, createWorker, wasmPaths: { mjs: '/m', wasm: '/w' } }));
    expect(engine.load).toHaveBeenCalledWith(expect.objectContaining({ device: 'webgpu', dtype: 'q4f16' }));
  });

  it('loads straight away when the weights are cached', async () => {
    const engine = fakeEngine();
    const hook = mount({ createEngine: () => engine, isCached: async () => true });
    await act(async () => hook.api.toggle());
    await flush();
    expect(hook.api.session.phase).toBe('ready');
    expect(hook.api.session.cached).toBe(true);
  });

  it('reports an unsupported browser', async () => {
    const hook = mount({ probe: async () => ({ supported: false }) });
    await act(async () => hook.api.toggle());
    await flush();
    expect(hook.api.notice).toBe('unsupported');
    expect(hook.api.switchOn).toBe(false);
  });

  it('answers locally, records both turns and the sources', async () => {
    const engine = fakeEngine('Widgets are components [docs](/products/widgets).');
    const hook = mount({ createEngine: () => engine });
    await bringUp(hook);
    let outcome: string | undefined;
    await act(async () => { outcome = await hook.api.ask('what are widgets', { locale: 'en', path: '/products/widgets', priorQuery: null }); });
    expect(outcome).toBe('handled');
    expect(hook.api.turns.map((turn) => turn.role)).toEqual(['user', 'assistant']);
    expect(hook.api.turns[1]?.text).toBe('Widgets are components [docs](/products/widgets).');
    expect(hook.api.turns[1]?.sources[0]?.href).toBe('/products/widgets');
    expect(hook.api.pending).toBe(false);
  });

  it('answers a greeting without generating', async () => {
    const engine = fakeEngine();
    const hook = mount({ createEngine: () => engine });
    await bringUp(hook);
    await act(async () => { await hook.api.ask('hello', { locale: 'en', path: '/', priorQuery: null }); });
    expect(hook.api.turns[1]?.text).toBe('GREETING_X');
    expect(engine.generate).not.toHaveBeenCalled();
  });

  it('falls back, drops the turns and disposes the engine when generation fails', async () => {
    const engine = fakeEngine();
    engine.generate.mockRejectedValueOnce(new Error('gpu lost'));
    const hook = mount({ createEngine: () => engine });
    await bringUp(hook);
    let outcome: string | undefined;
    await act(async () => { outcome = await hook.api.ask('what are widgets', { locale: 'en', path: '/', priorQuery: null }); });
    expect(outcome).toBe('fallback');
    expect(hook.api.turns).toEqual([]);
    expect(hook.api.notice).toBe('fallback');
    expect(engine.dispose).toHaveBeenCalled();
    expect(hook.api.session.phase).toBe('off');
  });

  it('asks the caller to use its fallback when local mode is not ready', async () => {
    const hook = mount({ createEngine: () => fakeEngine() });
    let outcome: string | undefined;
    await act(async () => { outcome = await hook.api.ask('what are widgets', { locale: 'en', path: '/', priorQuery: null }); });
    expect(outcome).toBe('fallback');
    expect(hook.api.turns).toEqual([]);
  });

  it('degrades to fallback when the engine fails to load', async () => {
    const engine = fakeEngine();
    engine.load.mockRejectedValueOnce(new Error('download failed'));
    const hook = mount({ createEngine: () => engine });
    await bringUp(hook);
    expect(hook.api.notice).toBe('fallback');
    expect(engine.dispose).toHaveBeenCalled();
  });

  it('disposes the engine on toggle-off and on cancel', async () => {
    const engine = fakeEngine();
    const hook = mount({ createEngine: () => engine });
    await bringUp(hook);
    await act(async () => hook.api.toggle());
    expect(engine.dispose).toHaveBeenCalledTimes(1);
    expect(hook.api.session.phase).toBe('off');
    await act(async () => hook.api.toggle());
    await flush();
    await act(async () => hook.api.cancel());
    expect(hook.api.session.phase).toBe('off');
  });

  it('disposes an engine created after the switch was turned off', async () => {
    const engine = fakeEngine();
    let release: () => void = () => {};
    const gate = new Promise<void>((resolve) => { release = resolve; });
    const hook = mount({ createEngine: async () => { await gate; return engine; } });
    await act(async () => hook.api.toggle());
    await flush();
    await act(async () => hook.api.confirm());
    await act(async () => hook.api.cancel());
    await act(async () => { release(); await gate; });
    await flush();
    expect(engine.dispose).toHaveBeenCalled();
    expect(engine.load).not.toHaveBeenCalled();
    expect(hook.api.session.phase).toBe('off');
  });
  it('disposes the active engine when unmounted', async () => {
    const engine = fakeEngine();
    const hook = mount({ createEngine: () => engine });
    await bringUp(hook);
    expect(engine.dispose).not.toHaveBeenCalled();
    act(() => root?.unmount());
    root = null;
    expect(engine.dispose).toHaveBeenCalledOnce();
  });

  it('transitions out of probing if probe() or isCached() rejects', async () => {
    const hook1 = mount({ probe: async () => { throw new Error('webgpu crashed'); } });
    await act(async () => hook1.api.toggle());
    await flush();
    expect(hook1.api.session.phase).toBe('off');
    expect(hook1.api.session.degraded).toBe(true);
    expect(hook1.api.notice).toBe('fallback');

    act(() => root?.unmount());
    root = null;

    const hook2 = mount({ isCached: async () => { throw new Error('cache api error'); } });
    await act(async () => hook2.api.toggle());
    await flush();
    expect(hook2.api.session.phase).toBe('off');
    expect(hook2.api.session.degraded).toBe(true);
  });

  it('ignores overlapping ask() without tearing down the active generation or engine', async () => {
    let finishFirst: (text: string) => void = () => {};
    const firstPromise = new Promise<string>((resolve) => {
      finishFirst = resolve;
    });
    const engine = fakeEngine();
    engine.generate.mockImplementationOnce(async ({ onToken }: { onToken?: (t: string) => void }) => {
      onToken?.('Widgets ');
      return await firstPromise;
    });
    const hook = mount({ createEngine: () => engine });
    await bringUp(hook);

    let firstOutcome: string | undefined;
    let secondOutcome: string | undefined;
    const p1 = act(async () => {
      firstOutcome = await hook.api.ask('what are widgets', {
        locale: 'en',
        path: '/',
        priorQuery: null,
      });
    });
    await flush();
    await act(async () => {
      secondOutcome = await hook.api.ask('second overlapping question', {
        locale: 'en',
        path: '/',
        priorQuery: null,
      });
    });
    expect(secondOutcome).toBe('handled');
    expect(engine.generate).toHaveBeenCalledTimes(1);
    expect(engine.dispose).not.toHaveBeenCalled();
    expect(hook.api.session.phase).toBe('ready');

    finishFirst('Widgets are modular components.');
    await p1;
    expect(firstOutcome).toBe('handled');
    expect(hook.api.turns).toHaveLength(2);
    expect(hook.api.turns[1]?.text).toBe('Widgets are modular components.');
    expect(engine.dispose).not.toHaveBeenCalled();
  });

  it('guards rapid double confirm() so only one engine is created and none leaks', async () => {
    const engines: ReturnType<typeof fakeEngine>[] = [];
    const hook = mount({
      createEngine: () => {
        const eng = fakeEngine();
        engines.push(eng);
        return eng;
      },
    });
    await act(async () => hook.api.toggle());
    await flush();
    expect(hook.api.session.phase).toBe('confirm');

    await act(async () => {
      hook.api.confirm();
      hook.api.confirm();
    });
    await flush();
    expect(engines).toHaveLength(1);
    expect(engines[0]?.load).toHaveBeenCalledTimes(1);
    expect(hook.api.session.phase).toBe('ready');
  });

  it('computes downloadLabel from effectiveDtype when model.dtype overrides capability.dtype', async () => {
    const hook = mount({
      model: { id: 'owner/model', revision: 'rev1', dtype: 'q4' },
      chat: {
        locales: { default: 'en', supported: ['en'] },
        browser: { downloadLabels: { q4f16: '~250 MB', q4: '~180 MB' } },
      },
      probe: async () => ({
        supported: true,
        device: 'webgpu',
        dtype: 'q4f16',
        downloadLabel: '~250 MB',
      }),
    });
    await act(async () => hook.api.toggle());
    await flush();
    expect(hook.api.session.phase).toBe('confirm');
    expect(hook.api.session.dtype).toBe('q4');
    expect(hook.api.session.downloadLabel).toBe('~180 MB');
  });
});
