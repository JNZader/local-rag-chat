import { describe, expect, it } from 'vitest';
import { readSmallModelManifest, resolveSmallModel } from '../src/browser/small-model.js';

const valid = { id: 'org/model-ONNX', revision: 'main', dtype: 'q4f16', baseModel: 'org/base', publishedAt: null };

describe('readSmallModelManifest', () => {
  it('accepts the staged manifest and keeps bump metadata', () => {
    expect(readSmallModelManifest(valid)).toEqual(valid);
    const published = readSmallModelManifest({ ...valid, publishedAt: '2026-01-01T00:00:00Z', usefulScore: 9, fixedTotal: 12, exportBackend: 'optimum' });
    expect(published).toMatchObject({ usefulScore: 9, fixedTotal: 12, exportBackend: 'optimum' });
  });

  it.each([
    [null, /object/],
    [{ ...valid, id: '' }, /id/],
    [{ ...valid, revision: undefined }, /revision/],
    [{ ...valid, dtype: 'fp32' }, /dtype/],
    [{ ...valid, baseModel: '' }, /baseModel/],
    [{ ...valid, publishedAt: 5 }, /publishedAt/],
  ])('rejects %j', (value, message) => {
    expect(() => readSmallModelManifest(value)).toThrow(message);
  });
});

describe('resolveSmallModel', () => {
  const staged = readSmallModelManifest(valid);
  const published = readSmallModelManifest({ ...valid, revision: 'ft-abc-202601010000', publishedAt: '2026-01-01T00:00:00Z' });
  const fallback = { id: 'onnx-community/other', dtype: 'q4' as const };

  it('keeps the fallback while the manifest is staged', () => {
    expect(resolveSmallModel(staged, { fallback })).toEqual({ id: 'onnx-community/other', revision: 'main', dtype: 'q4', source: 'fallback' });
  });

  it('switches to the manifest once a revision is published', () => {
    expect(resolveSmallModel(published, { fallback })).toEqual({ id: 'org/model-ONNX', revision: 'ft-abc-202601010000', dtype: 'q4f16', source: 'manifest' });
  });

  it('can pin the fallback or use a staged manifest when no fallback exists', () => {
    expect(resolveSmallModel(published, { fallback, useManifest: false }).source).toBe('fallback');
    expect(resolveSmallModel(staged).source).toBe('manifest');
    expect(resolveSmallModel(staged, { fallback: { id: 'x' } }).dtype).toBe('q4f16');
  });
});
