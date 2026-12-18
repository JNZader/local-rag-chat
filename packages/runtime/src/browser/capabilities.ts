import {
  DEFAULT_CACHE_NAME,
  DEFAULT_DOWNLOAD_LABELS,
  DEFAULT_WASM_MIN_MEMORY_GB,
} from '../core/defaults.js';
import type { LocalDevice, LocalDtype, LocalDtypePreference } from './types.js';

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
  /** Prefer lighter q4 weights on mobile/low-memory devices even when WebGPU f16 is present. Default true. */
  preferQ4OnMobile?: boolean;
  /** Explicit mobile override (defaults to userAgentData / userAgent detection). */
  isMobile?: boolean;
}

export interface SelectQuantizationOptions {
  /** Explicit override ('q4' | 'q4f16') or 'auto' (default). */
  requested?: LocalDtypePreference;
  /** Mobile device hint; prefers q4 when true in 'auto' mode. */
  isMobile?: boolean;
  /** Device memory hint in GB; prefers q4 when <= 4 in 'auto' mode. */
  deviceMemoryGb?: number | null;
  /** Quantization variants available in the manifest. */
  availableVariants?: readonly LocalDtype[];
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

const MOBILE_UA = /Android|iPhone|iPad|iPod|Mobile|IEMobile|Opera Mini/i;

/** Best-effort mobile detection from Client Hints (`userAgentData.mobile`) or `userAgent`. */
export function isMobileDevice(nav: Navigator | undefined = typeof navigator !== 'undefined' ? navigator : undefined): boolean {
  if (!nav) return false;
  const uaData = (nav as Navigator & { userAgentData?: { mobile?: boolean } }).userAgentData;
  if (typeof uaData?.mobile === 'boolean') return uaData.mobile;
  const ua = typeof nav.userAgent === 'string' ? nav.userAgent : '';
  return MOBILE_UA.test(ua);
}

/**
 * Selects the quantization dtype ('q4f16' or 'q4') for a probed backend.
 *
 * - Explicit overrides ('q4' | 'q4f16') win unless absent from `availableVariants`.
 * - In 'auto' mode: WebGPU with f16 uses 'q4f16' on desktop; WASM, mobile, or
 *   low-memory (<= 4 GB) devices fall back to lighter 'q4'.
 */
export function selectQuantization(
  probe: LocalProbe,
  options: SelectQuantizationOptions = {}
): LocalDtype {
  const available = options.availableVariants?.length ? options.availableVariants : null;
  const pickAvailable = (preferred: LocalDtype): LocalDtype => {
    if (!available || available.includes(preferred)) return preferred;
    return available[0] ?? preferred;
  };

  if (options.requested === 'q4' || options.requested === 'q4f16') {
    return pickAvailable(options.requested);
  }
  if (!probe.supported || probe.device === 'wasm') {
    return pickAvailable('q4');
  }
  if (options.isMobile) {
    return pickAvailable('q4');
  }
  if (options.deviceMemoryGb !== undefined && options.deviceMemoryGb !== null && options.deviceMemoryGb <= 4) {
    return pickAvailable('q4');
  }
  return pickAvailable(probe.dtype);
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
        const mobile = options.isMobile ?? isMobileDevice(nav);
        const lowMemory = (() => {
          const mem = deviceMemoryGb(nav);
          return mem !== null && mem <= 4;
        })();
        const preferQ4 = (options.preferQ4OnMobile ?? true) && (mobile || lowMemory);
        if (adapter.features.has('shader-f16') && !preferQ4) {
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
  const cleanId = modelId.replace(/^\/+|\/+$/g, '');
  if (!cleanId) return false;
  let pathname = url;
  try {
    pathname = new URL(url).pathname;
  } catch {
    // Relative URL or path-like string; match against raw string.
  }
  const boundedId = pathname.includes(`/${cleanId}/`) || pathname.startsWith(`${cleanId}/`);
  return boundedId && pathname.includes(weightFile(dtype));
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
