import { describe, expect, it, vi } from 'vitest';
import { createLocalEngine } from '../src/browser/engine.js';
import type { MainToWorker, WorkerToMain } from '../src/browser/protocol.js';
import { createWorkerController, type TransformersLike } from '../src/browser/worker-core.js';
import { workerErrorMessage } from '../src/browser/protocol.js';

class FakeWorker {
  onmessage: ((event: MessageEvent<WorkerToMain>) => void) | null = null;
  onerror: (() => void) | null = null;
  sent: MainToWorker[] = [];
  terminated = false;
  postMessage(message: MainToWorker) { this.sent.push(message); }
  terminate() { this.terminated = true; }
  emit(message: WorkerToMain) { this.onmessage?.({ data: message } as MessageEvent<WorkerToMain>); }
}

function engineWith(worker: FakeWorker, extra: Record<string, unknown> = {}) {
  return createLocalEngine({
    model: { id: 'org/m', revision: 'rev1' },
    createWorker: () => worker as unknown as Worker,
    ...extra,
  });
}

describe('createLocalEngine', () => {
  it('uses the injected worker factory and sends model, generation and wasm paths with load', async () => {
    const worker = new FakeWorker();
    const factory = vi.fn(() => worker as unknown as Worker);
    const engine = createLocalEngine({
      model: { id: 'org/m', revision: 'rev1' },
      generation: { temperature: 0.5 },
      wasmPaths: { mjs: '/a.mjs', wasm: '/a.wasm' },
      createWorker: factory,
    });
    const progress: number[] = [];
    const loading = engine.load({ device: 'webgpu', dtype: 'q4f16', onProgress: (p) => progress.push(p) });
    expect(factory).toHaveBeenCalledOnce();
    expect(worker.sent[0]).toMatchObject({
      type: 'load', device: 'webgpu', dtype: 'q4f16',
      model: { id: 'org/m', revision: 'rev1' },
      generation: { temperature: 0.5, maxNewTokens: 320, topK: 50 },
      wasmPaths: { mjs: '/a.mjs', wasm: '/a.wasm' },
    });
    worker.emit({ type: 'progress', progress: 30 });
    worker.emit({ type: 'ready' });
    await loading;
    expect(progress).toEqual([30]);
  });

  it('streams tokens and resolves with the final text', async () => {
    const worker = new FakeWorker();
    const engine = engineWith(worker);
    const tokens: string[] = [];
    const answer = engine.generate({ system: 's', question: 'q', onToken: (t) => tokens.push(t) });
    expect(worker.sent[0]).toEqual({ type: 'generate', requestId: 1, system: 's', question: 'q' });
    worker.emit({ type: 'token', text: 'He' });
    worker.emit({ type: 'token', text: 'llo' });
    worker.emit({ type: 'done', text: 'Hello' });
    await expect(answer).resolves.toBe('Hello');
    expect(tokens).toEqual(['He', 'llo']);
  });

  it('rejects on a worker error message and on worker.onerror', async () => {
    const worker = new FakeWorker();
    const engine = engineWith(worker);
    const first = engine.generate({ system: 's', question: 'q', onToken: () => {} });
    worker.emit({ type: 'error', message: 'boom' });
    await expect(first).rejects.toThrow('boom');
    const second = engine.load({ device: 'wasm', dtype: 'q4', onProgress: () => {} });
    worker.onerror?.();
    await expect(second).rejects.toThrow('local worker failed');
  });

  it('times out a stuck load and generation', async () => {
    vi.useFakeTimers();
    try {
      const engine = engineWith(new FakeWorker(), { loadTimeoutMs: 50, generateTimeoutMs: 80 });
      const load = engine.load({ device: 'wasm', dtype: 'q4', onProgress: () => {} });
      const loadAssertion = expect(load).rejects.toThrow('timed out');
      await vi.advanceTimersByTimeAsync(60);
      await loadAssertion;
      const gen = engine.generate({ system: 's', question: 'q', onToken: () => {} });
      const genAssertion = expect(gen).rejects.toThrow('generation timed out');
      await vi.advanceTimersByTimeAsync(90);
      await genAssertion;
    } finally {
      vi.useRealTimers();
    }
  });

  it('dispose terminates the worker, rejects pending work and refuses new calls', async () => {
    const worker = new FakeWorker();
    const engine = engineWith(worker);
    const pending = engine.generate({ system: 's', question: 'q', onToken: () => {} });
    engine.dispose();
    await expect(pending).rejects.toThrow('local engine disposed');
    expect(worker.terminated).toBe(true);
    await expect(engine.load({ device: 'wasm', dtype: 'q4', onProgress: () => {} })).rejects.toThrow('disposed');
    await expect(engine.generate({ system: 's', question: 'q', onToken: () => {} })).rejects.toThrow('disposed');
    engine.dispose();
  });
});

function fakeLib(overrides: Partial<TransformersLike> = {}) {
  const calls: { model?: string; options?: Record<string, unknown>; messages?: unknown; gen?: Record<string, unknown> } = {};
  const lib: TransformersLike = {
    env: { allowLocalModels: true, allowRemoteModels: false, useBrowserCache: false, backends: { onnx: { wasm: { numThreads: 4, wasmPaths: '' } } } },
    async pipeline(_task, model, options) {
      calls.model = model;
      calls.options = options;
      const generator = Object.assign(
        async (messages: unknown, gen: Record<string, unknown>) => {
          calls.messages = messages;
          calls.gen = gen;
          const streamer = gen.streamer as (text: string) => void;
          streamer('par');
          streamer('tial');
          return [{ generated_text: [{ role: 'assistant', content: 'final answer' }] }];
        },
        { tokenizer: {} }
      );
      return generator;
    },
    createStreamer: (_tokenizer, onText) => onText,
    ...overrides,
  };
  return { lib, calls };
}

const loadMessage = (extra: Partial<Extract<MainToWorker, { type: 'load' }>> = {}): MainToWorker => ({
  type: 'load', device: 'webgpu', dtype: 'q4f16',
  model: { id: 'org/m', revision: 'rev9' },
  generation: { maxNewTokens: 100, temperature: 0.1, topK: 7, repetitionPenalty: 1.3, enableThinking: false },
  ...extra,
});

describe('createWorkerController', () => {
  it('configures the runtime, loads the parameterized model and reports ready', async () => {
    const { lib, calls } = fakeLib();
    const posted: WorkerToMain[] = [];
    const controller = createWorkerController(lib, (m) => posted.push(m));
    await controller.handle(loadMessage({ wasmPaths: { mjs: '/o.mjs', wasm: '/o.wasm' } }));
    expect(calls.model).toBe('org/m');
    expect(calls.options).toMatchObject({ device: 'webgpu', dtype: 'q4f16', revision: 'rev9' });
    expect(lib.env.allowLocalModels).toBe(false);
    expect(lib.env.useBrowserCache).toBe(true);
    expect(lib.env.backends.onnx.wasm).toEqual({ numThreads: 1, wasmPaths: { mjs: '/o.mjs', wasm: '/o.wasm' } });
    expect(posted).toEqual([{ type: 'ready' }]);
  });

  it('leaves wasm paths alone when none are given and forwards total progress only', async () => {
    const { lib, calls } = fakeLib();
    const posted: WorkerToMain[] = [];
    await createWorkerController(lib, (m) => posted.push(m)).handle(loadMessage());
    expect(lib.env.backends.onnx.wasm?.wasmPaths).toBe('');
    const callback = calls.options?.progress_callback as (info: { status: string; progress?: number }) => void;
    callback({ status: 'download', progress: 10 });
    callback({ status: 'progress_total', progress: 41.6 });
    expect(posted.filter((m) => m.type === 'progress')).toEqual([{ type: 'progress', progress: 42 }]);
  });

  it('generates with the configured parameters and streams tokens', async () => {
    const { lib, calls } = fakeLib();
    const posted: WorkerToMain[] = [];
    const controller = createWorkerController(lib, (m) => posted.push(m));
    await controller.handle(loadMessage());
    await controller.handle({ type: 'generate', system: 'SYS', question: 'Q' });
    expect(calls.messages).toEqual([{ role: 'system', content: 'SYS' }, { role: 'user', content: 'Q' }]);
    expect(calls.gen).toMatchObject({
      max_new_tokens: 100, temperature: 0.1, top_k: 7, repetition_penalty: 1.3,
      tokenizer_encode_kwargs: { enable_thinking: false },
    });
    expect(posted.filter((m) => m.type === 'token')).toEqual([{ type: 'token', text: 'par' }, { type: 'token', text: 'tial' }]);
    expect(posted.at(-1)).toEqual({ type: 'done', text: 'final answer' });
  });

  it('folds the system prompt into the user turn when configured', async () => {
    const { lib, calls } = fakeLib();
    const controller = createWorkerController(lib, () => {});
    await controller.handle(loadMessage({
      generation: {
        maxNewTokens: 100, temperature: 0.1, topK: 7, repetitionPenalty: 1.3,
        enableThinking: false, foldSystemIntoUser: true,
      },
    }));
    await controller.handle({ type: 'generate', system: 'SYS', question: 'Q' });
    expect(calls.messages).toEqual([{ role: 'user', content: 'SYS\n\nQ' }]);
  });

  it('reports errors as messages: not loaded, empty answer, pipeline failure', async () => {
    const posted: WorkerToMain[] = [];
    const early = createWorkerController(fakeLib().lib, (m) => posted.push(m));
    await early.handle({ type: 'generate', system: 's', question: 'q' });
    expect(posted[0]).toEqual({ type: 'error', message: 'local model is not loaded' });

    const empty = fakeLib({
      async pipeline() {
        return Object.assign(async () => [{ generated_text: '' }], { tokenizer: {} });
      },
      createStreamer: () => undefined,
    });
    const emptyPosted: WorkerToMain[] = [];
    const controller = createWorkerController(empty.lib, (m) => emptyPosted.push(m));
    await controller.handle(loadMessage());
    await controller.handle({ type: 'generate', system: 's', question: 'q' });
    expect(emptyPosted.at(-1)).toEqual({ type: 'error', message: 'empty local answer' });

    const failing = fakeLib({ async pipeline() { throw new Error('no webgpu'); } });
    const failPosted: WorkerToMain[] = [];
    await createWorkerController(failing.lib, (m) => failPosted.push(m)).handle(loadMessage());
    expect(failPosted).toEqual([{ type: 'error', message: 'no webgpu' }]);
  });

  it('truncates and defaults worker error messages', () => {
    expect(workerErrorMessage(new Error('x'.repeat(500)))).toHaveLength(300);
    expect(workerErrorMessage('str')).toBe('local model failed');
  });
});
