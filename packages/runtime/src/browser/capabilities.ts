import {
  DEFAULT_CACHE_NAME,
  DEFAULT_DOWNLOAD_LABELS,
  DEFAULT_WASM_MIN_MEMORY_GB,
} from '../core/defaults.js';
import type { LocalDevice, LocalDtype } from './types.js';

export interface SupportedLocalBackend {
  supported: true;
  device: LocalDevice;
  dtype: LocalDtype;
  downloadLabel: string;
}

export type LocalProbe = SupportedLocalBackend | { supported: false };

export interface ProbeOptions {
  /** Labels shown before a download, per dtype. */
  downloadLabels?: Partial<Record<LocalDtype, string>>;
  /** Below this `navigator.deviceMemory` (GB) the WASM fallback is skipped. */
  wasmMinMemoryGb?: number;
}

interface GpuAdapterLike {
  features: { has(name: string): boolean };
}

interface GpuLike {
  requestAdapter(): Promise<GpuAdapterLike | null>;
}

function readGpu(nav: Navigator): GpuLike | null {
  const candidate = (nav as Navigator & { gpu?: GpuLike }).gpu;
  if (!candidate || typeof candidate.requestAdapter !== 'function') return null;
  return candidate;
}

function deviceMemoryGb(nav: Navigator): number | null {
  const value = (nav as Navigator & { deviceMemory?: number }).deviceMemory;
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/**
 * Single-thread WASM of a small model still needs several GB. `deviceMemory`
 * is missing on Firefox, so those browsers may still try and fall back on
 * error.
 */
export function wasmFallbackFeasible(
  nav: Navigator = navigator,
  minMemoryGb: number = DEFAULT_WASM_MIN_MEMORY_GB
): boolean {
  if (typeof WebAssembly === 'undefined') return false;
  const memory = deviceMemoryGb(nav);
  if (memory !== null && memory < minMemoryGb) return false;
  return true;
}

/**
 * Prefer WebGPU q4f16 when `shader-f16` is present. Without f16 the q4 graph
 * (fp32 activations) still runs on WebGPU. WASM q4 is the last resort and
 * stays single-threaded unless the host page is cross-origin isolated.
 */
export async function probeLocalBackend(
  nav: Navigator = navigator,
  options: ProbeOptions = {}
): Promise<LocalProbe> {
  const labels = { ...DEFAULT_DOWNLOAD_LABELS, ...options.downloadLabels };
  const gpu = readGpu(nav);
  if (gpu) {
    try {
      const adapter = await gpu.requestAdapter();
      if (adapter) {
        if (adapter.features.has('shader-f16')) {
          return { supported: true, device: 'webgpu', dtype: 'q4f16', downloadLabel: labels.q4f16 };
        }
        return { supported: true, device: 'webgpu', dtype: 'q4', downloadLabel: labels.q4 };
      }
    } catch {
      // Fall through to the WASM check.
    }
  }

  if (!wasmFallbackFeasible(nav, options.wasmMinMemoryGb)) return { supported: false };
  return { supported: true, device: 'wasm', dtype: 'q4', downloadLabel: labels.q4 };
}

function weightFile(dtype: LocalDtype): string {
  return dtype === 'q4f16' ? 'onnx/model_q4f16.onnx_data' : 'onnx/model_q4.onnx_data';
}

export function isCachedModelUrl(url: string, modelId: string, dtype: LocalDtype): boolean {
  return url.includes(modelId) && url.includes(weightFile(dtype));
}

/** True when the transformers.js Cache API already holds this dtype's weights. */
export async function isModelCached(
  modelId: string,
  dtype: LocalDtype,
  cacheName: string = DEFAULT_CACHE_NAME
): Promise<boolean> {
  if (typeof caches === 'undefined') return false;
  try {
    const names = await caches.keys();
    if (!names.includes(cacheName)) return false;
    const cache = await caches.open(cacheName);
    const keys = await cache.keys();
    return keys.some((request) => isCachedModelUrl(request.url, modelId, dtype));
  } catch {
    return false;
  }
}
