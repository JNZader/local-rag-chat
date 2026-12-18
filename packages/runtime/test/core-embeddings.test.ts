import { spawnSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { runBridge } from '../src/cli/commands.js';
import {
  buildChunkEmbeddings,
  cosineSimilarity,
  createHybridRetriever,
  embedText,
  l2Normalize,
  parseStaticEmbeddings,
  type StaticEmbeddingModel,
} from '../src/core/embeddings.js';
import { prepareTurn } from '../src/core/prepare.js';
import { CONFIG_PATH, CORPUS_PATH, config, corpus } from './helpers.js';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const BIN = join(root, 'dist', 'cli', 'bridge.js');

const toyModel: StaticEmbeddingModel = parseStaticEmbeddings({
  dim: 3,
  vectors: {
    widget: [1, 0, 0],
    widgets: [1, 0, 0],
    contraption: [0.98, 0.1, 0],
    gizmo: [0.96, 0.15, 0],
    pricing: [0, 1, 0],
    billing: [0, 0.99, 0.05],
    weather: [0, 0, 1],
    forecast: [0, 0, 1],
  },
});

describe('static embeddings math & parsing', () => {
  it('l2Normalize produces unit vectors and handles zero vectors', () => {
    const unit = l2Normalize([3, 4]);
    expect(unit[0]).toBeCloseTo(0.6, 5);
    expect(unit[1]).toBeCloseTo(0.8, 5);
    expect([...l2Normalize([0, 0])]).toEqual([0, 0]);
  });

  it('cosineSimilarity handles orthogonal, identical, opposite and mismatched vectors', () => {
    expect(cosineSimilarity([1, 0], [1, 0])).toBeCloseTo(1, 5);
    expect(cosineSimilarity([1, 0], [0, 1])).toBeCloseTo(0, 5);
    expect(cosineSimilarity([1, 0], [-1, 0])).toBeCloseTo(-1, 5);
    expect(cosineSimilarity([1, 0], [1, 0, 0])).toBe(0);
    expect(cosineSimilarity([0, 0], [1, 0])).toBe(0);
  });

  it('parseStaticEmbeddings validates shape and rejects mismatched dims', () => {
    expect(() => parseStaticEmbeddings({ dim: 0, vectors: {} })).toThrow(/dim/);
    expect(() => parseStaticEmbeddings({ dim: 3, vectors: { a: [1, 2] } })).toThrow(/length 3/);
    const parsed = parseStaticEmbeddings({
      dim: 2,
      vectors: { a: [3, 4] },
      chunkVectors: { c1: [0, 5] },
    });
    expect(parsed.vectors.a?.[0]).toBeCloseTo(0.6, 5);
    expect(parsed.chunkVectors?.c1?.[1]).toBeCloseTo(1, 5);
  });

  it('embedText mean-pools matching tokens and returns null on OOV text', () => {
    const vec = embedText('contraption gizmo', toyModel);
    expect(vec).not.toBeNull();
    expect(cosineSimilarity(vec!, toyModel.vectors.widget!)).toBeGreaterThan(0.95);
    expect(embedText('completely unknown words', toyModel)).toBeNull();
  });
});

describe('HybridRetriever (BM25 + static embeddings)', () => {
  it('rescues synonym/paraphrase queries that BM25 alone misses', () => {
    const hybrid = createHybridRetriever(config, toyModel, { minCosineScore: 0.5 });
    const res = hybrid.retrieve('tell me about contraptions and gizmos', corpus, 'en');
    expect(res.chunks.length).toBeGreaterThan(0);
    expect(res.chunks[0]?.slug).toBe('widgets');
    expect(res.scored?.[0]?.score).toBeGreaterThan(0);
  });

  it('abstains before LLM when neither BM25 nor cosine meets minCosineScore', async () => {
    const hybrid = createHybridRetriever(config, toyModel, { minCosineScore: 0.6 });
    const turn = await prepareTurn({
      config,
      query: 'weather forecast tomorrow',
      locale: 'en',
      chunks: corpus,
      retriever: hybrid,
    });
    expect(turn.kind).toBe('canned');
    if (turn.kind === 'canned') expect(turn.reason).toBe('no-evidence');
  });

  it('supports weighted fusion mode and enforces minHybridScore', () => {
    const chunkEmbeddings = buildChunkEmbeddings(corpus, toyModel);
    const hybrid = createHybridRetriever(config, toyModel, {
      fusion: 'weighted',
      bm25Weight: 0.4,
      semanticWeight: 0.6,
      minCosineScore: 0.5,
      minHybridScore: 0.2,
      chunkEmbeddings,
    });
    const hit = hybrid.retrieve('widgets', corpus, 'en');
    expect(hit.chunks[0]?.slug).toBe('widgets');
    expect(hit.scored?.[0]?.score).toBeGreaterThanOrEqual(0.2);

    const strict = createHybridRetriever(config, toyModel, {
      fusion: 'weighted',
      minCosineScore: 0.5,
      minHybridScore: 0.99,
    });
    expect(strict.retrieve('contraption', corpus, 'en').chunks).toEqual([]);
  });

  it('round-trips through local-rag-bridge prepare --embeddings with exact parity', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'rag-emb-'));
    try {
      const embPath = join(dir, 'static-embeddings.json');
      writeFileSync(
        embPath,
        JSON.stringify({
          dim: 3,
          vectors: {
            widget: [1, 0, 0],
            widgets: [1, 0, 0],
            contraption: [0.98, 0.1, 0],
            weather: [0, 0, 1],
          },
        }),
        'utf8'
      );
      const payload = {
        items: [
          { id: 'syn', query: 'tell me about contraptions', locale: 'en', path: '/' },
          { id: 'ood', query: 'weather tomorrow', locale: 'en', path: '/' },
        ],
      };

      const inProc = await runBridge(
        ['prepare', '--config', CONFIG_PATH, '--corpus', CORPUS_PATH, '--embeddings', embPath],
        () => JSON.stringify(payload)
      );
      expect(inProc.exitCode).toBe(0);
      const parsed = JSON.parse(inProc.stdout);
      expect(parsed.items[0].kind).toBe('generate');
      expect(parsed.items[0].chunks[0].slug).toBe('widgets');
      expect(parsed.items[1].kind).toBe('canned');
      expect(parsed.items[1].reason).toBe('no-evidence');

      const cli = spawnSync(
        process.execPath,
        [BIN, 'prepare', '--config', CONFIG_PATH, '--corpus', CORPUS_PATH, '--embeddings', embPath],
        { input: JSON.stringify(payload), encoding: 'utf8' }
      );
      expect(cli.status).toBe(0);
      expect(JSON.parse(cli.stdout)).toEqual(parsed);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
