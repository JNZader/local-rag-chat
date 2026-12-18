import type { SmallModelManifest } from '../core/types.js';
import type { LocalDtype } from './types.js';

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
  if (dtype !== 'q4' && dtype !== 'q4f16') throw new Error('small model dtype must be q4 or q4f16');
  if (typeof baseModel !== 'string' || baseModel.length === 0) {
    throw new Error('small model baseModel is required');
  }
  if (publishedAt !== null && typeof publishedAt !== 'string') {
    throw new Error('small model publishedAt must be a string or null');
  }
  const manifest: SmallModelManifest = { id, revision, dtype, baseModel, publishedAt };
  if (typeof value.exportBackend === 'string') manifest.exportBackend = value.exportBackend;
  if (typeof value.usefulScore === 'number') manifest.usefulScore = value.usefulScore;
  if (typeof value.fixedTotal === 'number') manifest.fixedTotal = value.fixedTotal;
  return manifest;
}

export interface FallbackModel {
  id: string;
  revision?: string;
  dtype?: LocalDtype;
}

export interface ResolvedModel {
  id: string;
  revision: string;
  /** Preferred dtype. The device probe may still pick another. */
  dtype: LocalDtype;
  source: 'manifest' | 'fallback';
}

export interface ResolveOptions {
  /** Model used while the manifest is unpublished, or when `useManifest` is false. */
  fallback?: FallbackModel;
  /** Set to false to pin the fallback even after a revision was published. */
  useManifest?: boolean;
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
    return {
      id: fallback.id,
      revision: fallback.revision ?? 'main',
      dtype: fallback.dtype ?? manifest.dtype,
      source: 'fallback',
    };
  }
  return { id: manifest.id, revision: manifest.revision, dtype: manifest.dtype, source: 'manifest' };
}
