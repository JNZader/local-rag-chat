import { describe, expect, it, vi } from 'vitest';
import {
  isMobileDevice,
  probeLocalBackend,
  selectQuantization,
  type LocalProbe,
} from '../src/browser/capabilities.js';
import { readSmallModelManifest, resolveSmallModel } from '../src/browser/small-model.js';
import { createWorkerController, type TransformersLike } from '../src/browser/worker-core.js';

const f16Gpu = {
  requestAdapter: async () => ({ features: { has: (name: string) => name === 'shader-f16' } }),
};

const nav = (props: Record<string, unknown>) => props as unknown as Navigator;

describe('automatic quantization selection by device capability', () => {
  it('selects q4f16 on desktop WebGPU with shader-f16 and q4 on WASM fallback', async () => {
    const webgpuProbe = await probeLocalBackend(nav({ gpu: f16Gpu, deviceMemory: 16 }));
    expect(webgpuProbe).toMatchObject({ supported: true, device: 'webgpu', dtype: 'q4f16' });
    expect(selectQuantization(webgpuProbe, { requested: 'auto' })).toBe('q4f16');

    const wasmProbe = await probeLocalBackend(nav({ gpu: undefined, deviceMemory: 8 }));
    expect(wasmProbe).toMatchObject({ supported: true, device: 'wasm', dtype: 'q4' });
    expect(selectQuantization(wasmProbe, { requested: 'auto' })).toBe('q4');
  });

  it('falls back to q4 on mobile or low-memory devices even when WebGPU shader-f16 exists', async () => {
    const mobileNav = nav({
      gpu: f16Gpu,
      userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148',
    });
    expect(isMobileDevice(mobileNav)).toBe(true);
    const mobileProbe = await probeLocalBackend(mobileNav);
    expect(mobileProbe).toMatchObject({ supported: true, device: 'webgpu', dtype: 'q4' });

    const clientHintMobile = nav({ gpu: f16Gpu, userAgentData: { mobile: true } });
    expect(isMobileDevice(clientHintMobile)).toBe(true);
    expect(await probeLocalBackend(clientHintMobile)).toMatchObject({ device: 'webgpu', dtype: 'q4' });

    const lowMemDesktop = nav({ gpu: f16Gpu, deviceMemory: 4 });
    expect(await probeLocalBackend(lowMemDesktop)).toMatchObject({ device: 'webgpu', dtype: 'q4' });

    const desktopProbe: LocalProbe = { supported: true, device: 'webgpu', dtype: 'q4f16', downloadLabel: '~300 MB' };
    expect(selectQuantization(desktopProbe, { requested: 'auto', isMobile: true })).toBe('q4');
    expect(selectQuantization(desktopProbe, { requested: 'auto', deviceMemoryGb: 4 })).toBe('q4');
  });

  it('honors explicit dtype overrides over auto selection', () => {
    const webgpuProbe: LocalProbe = { supported: true, device: 'webgpu', dtype: 'q4f16', downloadLabel: '~300 MB' };
    const wasmProbe: LocalProbe = { supported: true, device: 'wasm', dtype: 'q4', downloadLabel: '~250 MB' };
    expect(selectQuantization(webgpuProbe, { requested: 'q4' })).toBe('q4');
    expect(selectQuantization(wasmProbe, { requested: 'q4f16' })).toBe('q4f16');
  });

  it('supports multi-variant manifests with dtype: auto while remaining backwards-compatible', () => {
    const multi = readSmallModelManifest({
      id: 'org/model-ONNX',
      revision: 'v2',
      dtype: 'auto',
      baseModel: 'org/base',
      publishedAt: '2026-12-01T00:00:00Z',
      variants: {
        q4f16: { revision: 'v2-f16', file: 'onnx/model_q4f16.onnx' },
        q4: { revision: 'v2-q4', file: 'onnx/model_q4.onnx' },
      },
    });
    const webgpuProbe: LocalProbe = { supported: true, device: 'webgpu', dtype: 'q4f16', downloadLabel: 'dl' };
    const wasmProbe: LocalProbe = { supported: true, device: 'wasm', dtype: 'q4', downloadLabel: 'dl' };

    expect(resolveSmallModel(multi, { probe: webgpuProbe })).toEqual({
      id: 'org/model-ONNX',
      revision: 'v2-f16',
      dtype: 'q4f16',
      source: 'manifest',
    });
    expect(resolveSmallModel(multi, { probe: wasmProbe })).toEqual({
      id: 'org/model-ONNX',
      revision: 'v2-q4',
      dtype: 'q4',
      source: 'manifest',
    });
    expect(resolveSmallModel(multi, { probe: webgpuProbe, isMobile: true }).dtype).toBe('q4');
  });

  it('worker controller resolves model.dtype: auto to the probed dtype and preserves explicit override', async () => {
    const pipeline = vi.fn(async () => ({ tokenizer: {} }));
    const lib: TransformersLike = {
      env: { allowLocalModels: true, allowRemoteModels: false, useBrowserCache: false, backends: { onnx: {} } },
      pipeline,
      createStreamer: () => ({}),
    };
    const posted: unknown[] = [];
    const controller = createWorkerController(lib, (msg) => posted.push(msg));

    await controller.handle({
      type: 'load',
      device: 'wasm',
      dtype: 'q4',
      model: { id: 'org/model-ONNX', dtype: 'auto' },
      generation: { maxNewTokens: 64, temperature: 0.2, topK: 50, repetitionPenalty: 1.1, enableThinking: false },
    });
    expect(pipeline).toHaveBeenLastCalledWith('text-generation', 'org/model-ONNX', expect.objectContaining({ dtype: 'q4' }));

    await controller.handle({
      type: 'load',
      device: 'webgpu',
      dtype: 'q4f16',
      model: { id: 'org/model-ONNX', dtype: 'q4' },
      generation: { maxNewTokens: 64, temperature: 0.2, topK: 50, repetitionPenalty: 1.1, enableThinking: false },
    });
    expect(pipeline).toHaveBeenLastCalledWith('text-generation', 'org/model-ONNX', expect.objectContaining({ dtype: 'q4' }));
  });
});
