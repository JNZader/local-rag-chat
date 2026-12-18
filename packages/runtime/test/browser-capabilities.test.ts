import { afterEach, describe, expect, it, vi } from 'vitest';
import { isCachedModelUrl, isModelCached, probeLocalBackend, wasmFallbackFeasible } from '../src/browser/capabilities.js';

const nav = (gpu: unknown, deviceMemory?: number) => ({ gpu, deviceMemory }) as unknown as Navigator;
const MODEL = 'org/small-model';

afterEach(() => vi.unstubAllGlobals());

describe('probeLocalBackend', () => {
  it('selects q4f16 on WebGPU with shader-f16 and uses the configured label', async () => {
    const probe = await probeLocalBackend(
      nav({ requestAdapter: async () => ({ features: { has: (name: string) => name === 'shader-f16' } }) }),
      { downloadLabels: { q4f16: '~300 MB' } }
    );
    expect(probe).toEqual({ supported: true, device: 'webgpu', dtype: 'q4f16', downloadLabel: '~300 MB' });
  });

  it('selects q4 on WebGPU without f16', async () => {
    const probe = await probeLocalBackend(nav({ requestAdapter: async () => ({ features: { has: () => false } }) }));
    expect(probe).toMatchObject({ device: 'webgpu', dtype: 'q4' });
  });

  it('uses WASM only when memory allows, honouring the configured floor', async () => {
    expect(await probeLocalBackend(nav(undefined, 8))).toMatchObject({ supported: true, device: 'wasm', dtype: 'q4' });
    expect(await probeLocalBackend(nav(undefined, 4))).toEqual({ supported: false });
    expect(await probeLocalBackend(nav(undefined, 4), { wasmMinMemoryGb: 2 })).toMatchObject({ device: 'wasm' });
    expect(wasmFallbackFeasible(nav(undefined, 4))).toBe(false);
    expect(wasmFallbackFeasible(nav(undefined))).toBe(true);
  });

  it('falls through to WASM when the adapter request throws or returns null', async () => {
    const throwing = nav({ requestAdapter: async () => { throw new Error('gpu reset'); } }, 8);
    expect(await probeLocalBackend(throwing)).toMatchObject({ device: 'wasm' });
    expect(await probeLocalBackend(nav({ requestAdapter: async () => null }, 8))).toMatchObject({ device: 'wasm' });
  });
});

describe('model cache', () => {
  const base = `https://huggingface.co/${MODEL}/resolve/main/onnx`;

  it('matches the weight file for the dtype and model only', () => {
    expect(isCachedModelUrl(`${base}/model_q4f16.onnx_data`, MODEL, 'q4f16')).toBe(true);
    expect(isCachedModelUrl(`${base}/model_q4f16.onnx_data`, MODEL, 'q4')).toBe(false);
    expect(isCachedModelUrl(`${base}/model_q4.onnx_data`, MODEL, 'q4')).toBe(true);
    expect(isCachedModelUrl('https://example.com/model_q4f16.onnx_data', MODEL, 'q4f16')).toBe(false);
  });

  it('reports a hit only when the named cache holds the file', async () => {
    vi.stubGlobal('caches', {
      keys: async () => ['transformers-cache'],
      open: async () => ({ keys: async () => [new Request(`${base}/model_q4f16.onnx_data`)] }),
    });
    expect(await isModelCached(MODEL, 'q4f16')).toBe(true);
    expect(await isModelCached(MODEL, 'q4')).toBe(false);
    expect(await isModelCached(MODEL, 'q4f16', 'other-cache')).toBe(false);
  });

  it('is false without the Cache API or when it throws', async () => {
    vi.stubGlobal('caches', undefined);
    expect(await isModelCached(MODEL, 'q4f16')).toBe(false);
    vi.stubGlobal('caches', { keys: async () => { throw new Error('denied'); } });
    expect(await isModelCached(MODEL, 'q4f16')).toBe(false);
  });
});
