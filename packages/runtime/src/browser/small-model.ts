import type { SmallModelManifest, SmallModelVariant } from '../core/types.js';
import { selectQuantization, type LocalProbe } from './capabilities.js';
import type { LocalDtype, LocalDtypePreference } from './types.js';

export const SMALL_MODEL_DTYPES = ['q4', 'q4f16'] as const;

export type { SmallModelManifest };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Validates a parsed `small-model.json`. Throws with a message naming the field. */
export function readSmallModelManifest(value: unknown): SmallModelManifest {
  if (!isRecord(value)) throw new Error('small model manifest must be an object');
  const { id, revision, dtype, baseModel, publishedAt } = value;
  if (typeof id !== 'string' || id.length === 0) throw new Error('small model id is required');
  if (typeof revision !== 'string' || revision.length === 0) {
    throw new Error('small model revision is required');
  }
  if (dtype !== 'q4' && dtype !== 'q4f16' && dtype !== 'auto') {
    throw new Error('small model dtype must be q4, q4f16, or auto');
  }
  if (typeof baseModel !== 'string' || baseModel.length === 0) {
    throw new Error('small model baseModel is required');
  }
  if (publishedAt !== null && typeof publishedAt !== 'string') {
    throw new Error('small model publishedAt must be a string or null');
  }
  const manifest: SmallModelManifest = { id, revision, dtype, baseModel, publishedAt };
  if (value.variants !== undefined) {
    if (!isRecord(value.variants)) throw new Error('small model variants must be an object');
    const variants: Partial<Record<LocalDtype, SmallModelVariant>> = {};
    for (const key of SMALL_MODEL_DTYPES) {
      const entry = value.variants[key];
      if (entry === undefined) continue;
      if (!isRecord(entry)) throw new Error(`small model variants.${key} must be an object`);
      const variant: SmallModelVariant = {};
      if (typeof entry.revision === 'string') variant.revision = entry.revision;
      if (typeof entry.file === 'string') variant.file = entry.file;
      if (typeof entry.downloadLabel === 'string') variant.downloadLabel = entry.downloadLabel;
      variants[key] = variant;
    }
    manifest.variants = variants;
  }
  if (typeof value.exportBackend === 'string') manifest.exportBackend = value.exportBackend;
  if (typeof value.usefulScore === 'number') manifest.usefulScore = value.usefulScore;
  if (typeof value.fixedTotal === 'number') manifest.fixedTotal = value.fixedTotal;
  return manifest;
}

export interface FallbackModel {
  id: string;
  revision?: string;
  dtype?: LocalDtypePreference;
}

export interface ResolvedModel {
  id: string;
  revision: string;
  /** Preferred dtype, or 'auto' to defer to device capability probing. */
  dtype: LocalDtypePreference;
  source: 'manifest' | 'fallback';
  /** Per-quantization metadata from the manifest, when present. */
  variants?: Partial<Record<LocalDtype, SmallModelVariant>>;
  /** Optional variant-specific download size label when resolved against a probe. */
  downloadLabel?: string;
}

export interface ResolveOptions {
  /** Model used while the manifest is unpublished, or when `useManifest` is false. */
  fallback?: FallbackModel;
  /** Set to false to pin the fallback even after a revision was published. */
  useManifest?: boolean;
  /** Optional device probe used to resolve 'auto' or multi-variant manifests immediately. */
  probe?: LocalProbe;
  /** Optional mobile hint forwarded to `selectQuantization` when `probe` is provided. */
  isMobile?: boolean;
}

/**
 * Chooses the weights to load. A manifest whose `publishedAt` is null is
 * staged: it records a model that was trained but not yet released, so the
 * fallback (when given) stays active until a revision is published.
 */
export function resolveSmallModel(
  manifest: SmallModelManifest,
  options: ResolveOptions = {}
): ResolvedModel {
  const { fallback } = options;
  const usable = options.useManifest !== false && manifest.publishedAt !== null;
  if (fallback && !usable) {
    const requested = fallback.dtype ?? manifest.dtype;
    const dtype = options.probe
      ? selectQuantization(options.probe, { requested, isMobile: options.isMobile })
      : requested;
    return {
      id: fallback.id,
      revision: fallback.revision ?? 'main',
      dtype,
      source: 'fallback',
    };
  }
  const availableVariants = manifest.variants
    ? (Object.keys(manifest.variants) as LocalDtype[])
    : undefined;
  if (options.probe) {
    const picked = selectQuantization(options.probe, {
      requested: manifest.dtype,
      availableVariants,
      isMobile: options.isMobile,
    });
    const variant = manifest.variants?.[picked];
    return {
      id: manifest.id,
      revision: variant?.revision ?? manifest.revision,
      dtype: picked,
      source: 'manifest',
      ...(variant?.downloadLabel ? { downloadLabel: variant.downloadLabel } : {}),
    };
  }
  const directVariant = manifest.dtype !== 'auto' ? manifest.variants?.[manifest.dtype] : undefined;
  return {
    id: manifest.id,
    revision: directVariant?.revision ?? manifest.revision,
    dtype: manifest.dtype,
    source: 'manifest',
    ...(manifest.variants ? { variants: manifest.variants } : {}),
    ...(directVariant?.downloadLabel ? { downloadLabel: directVariant.downloadLabel } : {}),
  };
}
