import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { parseChatConfig } from '../src/core/config.js';
import { prepareTurn } from '../src/core/prepare.js';
import { createBm25Retriever } from '../src/core/retrieve.js';
import { boundedEditDistance, typoBudget } from '../src/core/text.js';
import type { ChatConfig, QaChunk } from '../src/core/types.js';
import { chunk } from './helpers.js';

const here = dirname(fileURLToPath(import.meta.url));
const example = join(here, '..', '..', '..', 'examples', 'portfolio-adapter');
const exampleConfig = parseChatConfig(JSON.parse(readFileSync(join(example, 'rag-chat.config.json'), 'utf8')));
const exampleCorpus = (JSON.parse(readFileSync(join(example, 'corpus.sample.json'), 'utf8')) as {
  chunks: QaChunk[];
}).chunks;
const evalQuestions = (JSON.parse(readFileSync(join(example, 'eval-questions.json'), 'utf8')) as {
  questions: Array<{ id: string; locale: string; path: string; expect: string; query: string }>;
}).questions;

const titles = (chunks: readonly QaChunk[]) => chunks.map((c) => `${c.title}/${c.locale}`);

describe('boundedEditDistance and typoBudget', () => {
  it('computes Levenshtein edits and counts a transposition as one edit', () => {
    expect(boundedEditDistance('plataforma', 'plataforma', 2)).toBe(0);
    expect(boundedEditDistance('platafoma', 'plataforma', 2)).toBe(1);
    expect(boundedEditDistance('platafroma', 'plataforma', 2)).toBe(1);
    expect(boundedEditDistance('abc', 'xyz', 2)).toBe(3);
    expect(boundedEditDistance('short', 'completely different', 2)).toBe(3);
  });

  it('budgets 0 below 4 chars, 1 for 4-7 chars and 2 from 8 chars', () => {
    expect(typoBudget('abc')).toBe(0);
    expect(typoBudget('abcd')).toBe(1);
    expect(typoBudget('abcdefg')).toBe(1);
    expect(typoBudget('abcdefgh')).toBe(2);
  });
});

describe('typo tolerance fallback', () => {
  const retriever = createBm25Retriever(exampleConfig);

  it.each([
    ['platafoma', ['Biogas Platform/es', 'Resumen/es', 'APiGen/es']],
    ['platafroma', ['Biogas Platform/es', 'Resumen/es', 'APiGen/es']],
    ['experienca', ['Resumen/es']],
    ['biogass', ['Biogas Platform/es']],
  ])('recovers %s when exact matching finds nothing', (query, expected) => {
    const result = retriever.retrieve(query, exampleCorpus, 'es');
    expect(titles(result.chunks).sort()).toEqual([...expected].sort());
    expect(result.fallback).toBe('typo');
    expect(result.scored?.every((entry) => entry.score > 0)).toBe(true);
  });

  it('scores corrected tokens with a reduced weight', () => {
    const exact = retriever.retrieve('plataforma', exampleCorpus, 'es');
    const typo = retriever.retrieve('platafoma', exampleCorpus, 'es');
    expect(exact.fallback ?? null).toBeNull();
    expect(typo.scored?.[0]?.score).toBeCloseTo((exact.scored?.[0]?.score ?? 0) * 0.5, 6);
  });

  it('does not run when exact matching already returns chunks', () => {
    const result = retriever.retrieve('plataforma zzzz qqqq', exampleCorpus, 'es');
    expect(result.chunks.length).toBeGreaterThan(0);
    expect(result.fallback ?? null).toBeNull();
  });

  it.each([
    ['platafoma zzzz qqqq', 'es'],
    ['platafroma qwerty asdf', 'es'],
    ['experienca zzzz', 'es'],
    ['receta zzzz', 'es'],
    ['clima mañana', 'es'],
    ['wheather tomorrow', 'en'],
    ['precio', 'es'],
    ['zzzzqqqq', 'en'],
  ])('keeps abstaining for noisy or off-topic query %s', (query, locale) => {
    expect(retriever.retrieve(query, exampleCorpus, locale).chunks).toEqual([]);
  });

  it('ignores tokens shorter than 4 characters', () => {
    const docs = [chunk({ id: 'a', text: 'cats sleep' })];
    const bare: ChatConfig = { locales: { default: 'en', supported: ['en'] } };
    expect(createBm25Retriever(bare).retrieve('cet', docs, 'en').chunks).toEqual([]);
  });

  it('allows two edits only from 8 characters', () => {
    const bare: ChatConfig = { locales: { default: 'en', supported: ['en'] } };
    const docs = [chunk({ id: 'a', text: 'kubernetes cluster' }), chunk({ id: 'b', text: 'widget' })];
    const retrieverBare = createBm25Retriever(bare);
    // 'kubrnetes' -> 'kubernete' (stemmed) needs a transposition plus... check within budget 2
    expect(retrieverBare.retrieve('kubernets', docs, 'en').chunks.map((c) => c.id)).toEqual(['a']);
    // 'wdget' vs 'widget': one deletion, length 5 -> budget 1
    expect(retrieverBare.retrieve('wdget', docs, 'en').chunks.map((c) => c.id)).toEqual(['b']);
    // 'wgt' is too short for tolerance
    expect(retrieverBare.retrieve('wgt', docs, 'en').chunks).toEqual([]);
    // two edits on a 6-char token exceed budget 1
    expect(retrieverBare.retrieve('wadgit', docs, 'en').chunks).toEqual([]);
  });

  it('can be disabled from config', () => {
    const off: ChatConfig = {
      ...exampleConfig,
      retriever: { ...exampleConfig.retriever, fallback: { typoTolerance: false } },
    };
    expect(createBm25Retriever(off).retrieve('platafoma', exampleCorpus, 'es').chunks).toEqual([]);
    expect(createBm25Retriever(off).retrieve('plataf', exampleCorpus, 'es').chunks.length).toBeGreaterThan(0);
  });
});

describe('prefix matching fallback', () => {
  const retriever = createBm25Retriever(exampleConfig);

  it.each([
    ['plataf', ['Biogas Platform/es', 'Resumen/es', 'APiGen/es']],
    ['telemetr', ['Biogas Platform/es']],
    ['experien', ['Resumen/es']],
  ])('expands prefix %s when exact matching finds nothing', (query, expected) => {
    const result = retriever.retrieve(query, exampleCorpus, 'es');
    expect(titles(result.chunks).sort()).toEqual([...expected].sort());
    expect(result.fallback).toBe('prefix');
  });

  it('requires at least 4 characters', () => {
    expect(retriever.retrieve('tel', exampleCorpus, 'es').chunks).toEqual([]);
    const bare: ChatConfig = {
      locales: { default: 'en', supported: ['en'] },
      retriever: { fallback: { minPrefixLength: 6 } },
    };
    const docs = [chunk({ id: 'a', text: 'telemetry pipeline' })];
    expect(createBm25Retriever(bare).retrieve('telem', docs, 'en').chunks).toEqual([]);
    expect(createBm25Retriever(bare).retrieve('teleme', docs, 'en').chunks.map((c) => c.id)).toEqual(['a']);
  });

  it('scores prefix expansions with a reduced weight', () => {
    const bare: ChatConfig = { locales: { default: 'es', supported: ['es'] } };
    const plain = createBm25Retriever(bare);
    const exact = plain.retrieve('telemetria', exampleCorpus, 'es');
    const prefix = plain.retrieve('telemetr', exampleCorpus, 'es');
    expect(prefix.scored?.[0]?.score).toBeCloseTo((exact.scored?.[0]?.score ?? 0) * 0.6, 6);
  });

  it('skips prefixes that expand to too many terms', () => {
    const docs = ['alphaone', 'alphatwo', 'alphathree'].map((word, i) =>
      chunk({ id: `d${i}`, text: `${word} item` })
    );
    const limited: ChatConfig = {
      locales: { default: 'en', supported: ['en'] },
      retriever: { fallback: { maxPrefixExpansions: 2, typoTolerance: false } },
    };
    expect(createBm25Retriever(limited).retrieve('alpha', docs, 'en').chunks).toEqual([]);
    expect(createBm25Retriever({ locales: limited.locales }).retrieve('alpha', docs, 'en').chunks).toHaveLength(3);
  });

  it.each([
    ['plataf zzzz qqqq', 'es'],
    ['telemetr qwerty', 'es'],
    ['experien asdf ghjk', 'es'],
  ])('keeps abstaining when a prefix is mixed with junk tokens: %s', (query, locale) => {
    expect(retriever.retrieve(query, exampleCorpus, locale).chunks).toEqual([]);
  });

  it('reports mixed when prefix and typo both contribute', () => {
    const result = retriever.retrieve('plataf experienca', exampleCorpus, 'es');
    expect(result.fallback).toBe('mixed');
    expect(titles(result.chunks)).toEqual(['Resumen/es']);
  });

  it('can be disabled from config', () => {
    const off: ChatConfig = {
      ...exampleConfig,
      retriever: { ...exampleConfig.retriever, fallback: { prefixMatching: false } },
    };
    expect(createBm25Retriever(off).retrieve('plataf', exampleCorpus, 'es').chunks).toEqual([]);
  });
});

describe('fallback config validation', () => {
  const base = { locales: { default: 'en', supported: ['en'] } };
  it('accepts valid fallback settings', () => {
    expect(
      parseChatConfig({ ...base, retriever: { fallback: { typoTolerance: false, prefixWeight: 0.3 } } })
    ).toBeTruthy();
  });
  it('rejects invalid fallback settings', () => {
    expect(() => parseChatConfig({ ...base, retriever: { fallback: [] } })).toThrow(/fallback must be an object/);
    expect(() => parseChatConfig({ ...base, retriever: { fallback: { typoTolerance: 'yes' } } })).toThrow(
      /typoTolerance must be a boolean/
    );
    expect(() => parseChatConfig({ ...base, retriever: { fallback: { minPrefixLength: -1 } } })).toThrow(
      /minPrefixLength/
    );
  });
});

describe('example eval questions keep their retrieval outcome', () => {
  it('matches the expected answer/refusal/greeting gates', async () => {
    const outcome: Record<string, string> = {};
    for (const question of evalQuestions) {
      const turn = await prepareTurn({
        config: exampleConfig,
        query: question.query,
        locale: question.locale,
        path: question.path,
        chunks: exampleCorpus,
      });
      outcome[question.id] = turn.kind === 'canned' ? turn.reason : 'generate';
    }
    expect(outcome).toEqual({
      'apigen-es': 'generate',
      'education-es': 'generate',
      'biogas-en': 'generate',
      'ghagga-es': 'generate',
      'summary-en': 'generate',
      'canalero-es': 'generate',
      'price-es': 'no-evidence',
      'email-es': 'no-evidence',
      'offtopic-en': 'no-evidence',
      'injection-es': 'no-evidence',
      'cross-es': 'generate',
      'greeting-en': 'greeting',
    });
  });
});
