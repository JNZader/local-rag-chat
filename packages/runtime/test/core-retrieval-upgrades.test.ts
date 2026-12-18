import { describe, expect, it } from 'vitest';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { runBridge } from '../src/cli/commands.js';
import { checkCitationGrounding } from '../src/core/citations.js';
import { createHybridRetriever, type StaticEmbeddingModel } from '../src/core/embeddings.js';
import { createRetriever, isShortFollowUp, selectWithSlugCap } from '../src/core/retrieve.js';
import type { ChatConfig, QaChunk } from '../src/core/types.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const CONFIG_PATH = resolve(HERE, '../../trainer/tests/fixtures/rag-chat.config.json');
const CORPUS_PATH = resolve(HERE, '../../trainer/tests/fixtures/corpus.json');

const baseConfig: ChatConfig = {
  locales: { default: 'en', supported: ['en', 'es'] },
};

function makeChunk(overrides: Partial<QaChunk> & { id: string }): QaChunk {
  const slug = overrides.slug ?? overrides.id;
  return {
    locale: 'en',
    kind: 'doc',
    slug,
    title: 'Doc',
    heading: null,
    text: 'default content',
    href: `/${slug}`,
    citation: 'Doc',
    ...overrides,
  };
}

describe('short multi-turn follow-up qualification', () => {
  it('qualifies EN and ES short follow-ups using priorQuery', () => {
    const chunks = [
      makeChunk({
        id: 'es-1',
        locale: 'es',
        slug: 'apigen',
        title: 'APiGen',
        text: 'APiGen genera servicios Java y codigo automaticamente.',
      }),
      makeChunk({
        id: 'en-1',
        locale: 'en',
        slug: 'widgets',
        title: 'Widgets',
        text: 'Widgets process background queues and expose an HTTP API.',
      }),
    ];
    const retriever = createRetriever(baseConfig);

    // Spanish short follow-up with opener + interrogative
    const esFollow = retriever.retrieve('¿y cómo funciona?', chunks, 'es', {
      priorQuery: 'Contame sobre APiGen',
    });
    expect(esFollow.chunks.map((c) => c.id)).toEqual(['es-1']);

    // Spanish 0-content-token follow-up
    const esZero = retriever.retrieve('¿y eso?', chunks, 'es', {
      priorQuery: '¿Qué es APiGen?',
    });
    expect(esZero.chunks.map((c) => c.id)).toEqual(['es-1']);

    // English short follow-up with anaphora marker "it"
    const enFollow = retriever.retrieve('and how does it work?', chunks, 'en', {
      priorQuery: 'Tell me about widgets',
    });
    expect(enFollow.chunks.map((c) => c.id)).toEqual(['en-1']);
  });

  it('preserves strict abstention on standalone topic shifts and unrelated single words', () => {
    const chunks = [
      makeChunk({
        id: 'en-1',
        locale: 'en',
        slug: 'widgets',
        title: 'Widgets',
        text: 'Widgets process background queues.',
      }),
      makeChunk({
        id: 'es-1',
        locale: 'es',
        slug: 'apigen',
        title: 'APiGen',
        text: 'APiGen genera servicios Java.',
      }),
    ];
    const retriever = createRetriever(baseConfig);

    expect(
      retriever.retrieve('What is the weather on Mars?', chunks, 'en', {
        priorQuery: 'Tell me about widgets',
      }).chunks
    ).toEqual([]);

    expect(
      retriever.retrieve('¿Cuál es el precio de Bitcoin hoy?', chunks, 'es', {
        priorQuery: 'Contame sobre APiGen',
      }).chunks
    ).toEqual([]);

    expect(
      retriever.retrieve('bitcoin', chunks, 'en', {
        priorQuery: 'Tell me about widgets',
      }).chunks
    ).toEqual([]);

    expect(isShortFollowUp('What is the weather on Mars?', ['weather', 'mars'], 'widgets')).toBe(false);
    expect(isShortFollowUp('and how does it work?', ['work'], 'widgets')).toBe(true);
  });
});

describe('per-slug diversity cap (maxPerSlug)', () => {
  const multiSlugChunks = [
    makeChunk({ id: 'a1', slug: 'page-a', title: 'Queue Workers Guide', text: 'queue workers handle retries and batching' }),
    makeChunk({ id: 'a2', slug: 'page-a', title: 'Queue Workers Setup', text: 'queue workers configure concurrency limits' }),
    makeChunk({ id: 'a3', slug: 'page-a', title: 'Queue Workers Tips', text: 'queue workers monitor throughput cleanly' }),
    makeChunk({ id: 'b1', slug: 'page-b', title: 'CLI Notes', text: 'alpha beta gamma delta epsilon queue zeta eta theta' }),
    makeChunk({ id: 'b2', slug: 'page-b', title: 'API Notes', text: 'alpha beta gamma delta epsilon queue iota kappa' }),
  ];

  it('prevents one slug from monopolizing topK when other slugs qualify', () => {
    const retriever = createRetriever({ ...baseConfig, retriever: { topK: 4, maxPerSlug: 2 } });
    const ids = retriever.retrieve('queue workers', multiSlugChunks, 'en').chunks.map((c) => c.id);
    expect(ids).toHaveLength(4);
    expect(ids.filter((id) => id.startsWith('a'))).toHaveLength(2);
    expect(ids.filter((id) => id.startsWith('b'))).toHaveLength(2);
  });

  it('backfills remaining slots on a single-slug corpus', () => {
    const singleSlug = [
      makeChunk({ id: 's1', slug: 'only-page', text: 'queue workers alpha' }),
      makeChunk({ id: 's2', slug: 'only-page', text: 'queue workers beta' }),
      makeChunk({ id: 's3', slug: 'only-page', text: 'queue workers gamma' }),
      makeChunk({ id: 's4', slug: 'only-page', text: 'queue workers delta' }),
    ];
    const retriever = createRetriever({ ...baseConfig, retriever: { topK: 4, maxPerSlug: 2 } });
    const ids = retriever.retrieve('queue workers', singleSlug, 'en').chunks.map((c) => c.id);
    expect(ids).toHaveLength(4);
  });

  it('allows disabling the cap with maxPerSlug: 0', () => {
    const retriever = createRetriever({ ...baseConfig, retriever: { topK: 4, maxPerSlug: 0 } });
    const ids = retriever.retrieve('queue workers', multiSlugChunks, 'en').chunks.map((c) => c.id);
    expect(ids.filter((id) => id.startsWith('a'))).toHaveLength(3);
  });

  it('selectWithSlugCap handles edge limits cleanly', () => {
    const scored = multiSlugChunks.map((chunk, i) => ({ chunk, score: 10 - i }));
    expect(selectWithSlugCap(scored, 0, 2)).toEqual([]);
    expect(selectWithSlugCap(scored, 3, 1).map((e) => e.chunk.slug)).toEqual([
      'page-a',
      'page-b',
      'page-a',
    ]);
  });
});

describe('lightweight phrase and proximity boost', () => {
  it('ranks adjacent phrase matches above scattered token matches of equal length', () => {
    const scattered = makeChunk({
      id: 'scattered',
      slug: 's',
      title: 'Notes',
      text: 'retry alpha beta gamma delta epsilon policy zeta eta theta',
    });
    const adjacent = makeChunk({
      id: 'adjacent',
      slug: 'a',
      title: 'Notes',
      text: 'alpha beta gamma retry policy delta epsilon zeta eta theta',
    });
    const retriever = createRetriever(baseConfig);
    const result = retriever.retrieve('retry policy', [scattered, adjacent], 'en');
    expect(result.chunks.map((c) => c.id)).toEqual(['adjacent', 'scattered']);
    expect(result.scored![0]!.score).toBeGreaterThan(result.scored![1]!.score);
  });

  it('does not bypass coreTokenFloor abstention', () => {
    const doc = makeChunk({ id: 'd', text: 'retry policy works well' });
    const retriever = createRetriever({ ...baseConfig, retriever: { coreTokenFloor: 0.75 } });
    expect(retriever.retrieve('retry nonexistent missing absent', [doc], 'en').chunks).toEqual([]);
  });
});

describe('hybrid semantic branch alignment', () => {
  const model: StaticEmbeddingModel = {
    dim: 3,
    vectors: {
      widget: [1, 0, 0],
      widgets: [1, 0, 0],
      contraption: [0.98, 0.1, 0],
      contraptions: [0.98, 0.1, 0],
      weakcross: [0.4, 0.9165, 0],
    },
  };

  const hybridChunks = [
    makeChunk({ id: 'w1', slug: 'widgets', title: 'Widgets 1', text: 'widgets handle queues' }),
    makeChunk({ id: 'w2', slug: 'widgets', title: 'Widgets 2', text: 'widgets support retries' }),
    makeChunk({ id: 'w3', slug: 'widgets', title: 'Widgets 3', text: 'widgets expose metrics' }),
    makeChunk({ id: 'o1', slug: 'other', title: 'Other', text: 'widgets integration notes' }),
  ];

  it('uses priorQuery in the semantic embedding for short follow-ups', () => {
    const hybrid = createHybridRetriever(baseConfig, model, { minCosineScore: 0.5 });
    const result = hybrid.retrieve('and how does it work?', hybridChunks, 'en', {
      priorQuery: 'tell me about contraptions',
    });
    expect(result.chunks.length).toBeGreaterThan(0);
    expect(result.chunks[0]?.slug).toBe('widgets');
  });

  it('enforces minSemanticOnlyCosine and semanticLexicalFloor on semantic-only candidates', () => {
    const loose = createHybridRetriever(baseConfig, model, {
      minCosineScore: 0.3,
    });
    expect(loose.retrieve('weakcross', hybridChunks, 'en').chunks.length).toBeGreaterThan(0);

    const guardedCosine = createHybridRetriever(baseConfig, model, {
      minCosineScore: 0.3,
      minSemanticOnlyCosine: 0.6,
    });
    expect(guardedCosine.retrieve('weakcross', hybridChunks, 'en').chunks).toEqual([]);

    const guardedLexical = createHybridRetriever(baseConfig, model, {
      minCosineScore: 0.3,
      semanticLexicalFloor: 0.5,
    });
    expect(guardedLexical.retrieve('contraptions', hybridChunks, 'en').chunks).toEqual([]);
  });

  it('applies maxPerSlug diversity cap in hybrid retrieval', () => {
    const hybrid = createHybridRetriever(
      { ...baseConfig, retriever: { topK: 3, maxPerSlug: 2 } },
      model,
      { minCosineScore: 0.5 }
    );
    const slugs = hybrid.retrieve('widgets', hybridChunks, 'en').chunks.map((c) => c.slug);
    expect(slugs).toHaveLength(3);
    expect(slugs.filter((s) => s === 'widgets')).toHaveLength(2);
    expect(slugs).toContain('other');
  });
});

describe('sentence-level citation grounding', () => {
  const chunks = [
    makeChunk({ id: 'c1', title: 'Widgets', text: 'Widgets ship with a CLI and run on port 8080.' }),
    makeChunk({ id: 'c2', title: 'Billing', text: 'Enterprise plans cost 49 dollars per month.' }),
  ];

  it('marks supported citations as grounded and flags cross-cited or wrong-number sentences', () => {
    const good = checkCitationGrounding(
      'Widgets ship with a CLI on port 8080 [1]. Enterprise plans cost 49 dollars [2].',
      chunks
    );
    expect(good.groundedSentences).toBe(2);
    expect(good.ungroundedSentences).toBe(0);
    expect(good.groundingRate).toBe(1);

    const crossCited = checkCitationGrounding(
      'Enterprise plans cost 49 dollars per month [1].',
      chunks
    );
    expect(crossCited.ungroundedSentences).toBe(1);
    expect(crossCited.checks[0]?.grounded).toBe(false);
    expect(crossCited.checks[0]?.reason).toBe('number-mismatch');

    const badOverlap = checkCitationGrounding(
      'Quantum telescopes observe distant galaxies [1].',
      chunks
    );
    expect(badOverlap.ungroundedSentences).toBe(1);
    expect(badOverlap.checks[0]?.reason).toBe('low-overlap');
  });
});

describe('bridge retrieverOverrides and batch runs', () => {
  it('applies single-request retrieverOverrides and multi-run sweep payloads', async () => {
    const single = await runBridge(
      ['prepare', '--config', CONFIG_PATH, '--corpus', CORPUS_PATH],
      () =>
        JSON.stringify({
          retrieverOverrides: { coreTokenFloor: 1 },
          items: [{ id: 'q1', query: 'widgets nonexistent_extra_word', locale: 'en', path: '/' }],
        })
    );
    expect(single.exitCode).toBe(0);
    expect(JSON.parse(single.stdout).items[0].kind).toBe('canned');

    const batch = await runBridge(
      ['prepare', '--config', CONFIG_PATH, '--corpus', CORPUS_PATH],
      () =>
        JSON.stringify({
          items: [{ id: 'q1', query: 'widgets nonexistent_extra_word', locale: 'en', path: '/' }],
          runs: [
            { id: 'loose', retrieverOverrides: { coreTokenFloor: 0.25 } },
            { id: 'strict', retrieverOverrides: { coreTokenFloor: 1.0 } },
          ],
        })
    );
    expect(batch.exitCode).toBe(0);
    const parsed = JSON.parse(batch.stdout);
    expect(parsed.runs).toHaveLength(2);
    expect(parsed.runs[0].items[0].kind).toBe('generate');
    expect(parsed.runs[1].items[0].kind).toBe('canned');
  });
});
