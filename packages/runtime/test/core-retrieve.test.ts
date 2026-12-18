import { describe, expect, it } from 'vitest';
import { createRetriever, retrieveChunks } from '../src/core/retrieve.js';
import type { ChatConfig } from '../src/core/types.js';
import { chunk, config, corpus } from './helpers.js';

const bare: ChatConfig = { locales: { default: 'en', supported: ['en', 'es'] } };

describe('retrieveChunks', () => {
  it('returns nothing for an empty or stopword-only query', () => {
    expect(retrieveChunks('   ', corpus, 'en', config)).toEqual([]);
    expect(retrieveChunks('what is the', corpus, 'en', config)).toEqual([]);
  });

  it('returns nothing when no chunk reaches the floor', () => {
    expect(retrieveChunks('weather tomorrow in paris', corpus, 'en', config)).toEqual([]);
  });

  it('ranks the matching chunk first and scopes by locale', () => {
    const hits = retrieveChunks('what are widgets', corpus, 'en', config);
    expect(hits[0]?.id).toBe('en:doc:widgets:0');
    expect(hits.every((entry) => entry.locale === 'en')).toBe(true);
    expect(retrieveChunks('widgets', corpus, 'es', config).map((entry) => entry.id)).toEqual([
      'es:doc:widgets:0',
    ]);
  });

  it('keeps a chunk exactly at the 0.25 floor and drops one below it', () => {
    const floorChunk = chunk({ id: 'floor', text: 'unique token only' });
    expect(retrieveChunks('alpha beta gamma unique', [floorChunk], 'en', bare).map((c) => c.id)).toEqual([
      'floor',
    ]);
    expect(retrieveChunks('alpha beta gamma delta unique', [floorChunk], 'en', bare)).toEqual([]);
  });

  it('honours a configured floor and topK', () => {
    const many = Array.from({ length: 6 }, (_, index) =>
      chunk({ id: `c${index}`, slug: `s${index}`, text: `shared marker ${'x '.repeat(index)}` })
    );
    expect(retrieveChunks('shared marker', many, 'en', bare)).toHaveLength(4);
    const wide: ChatConfig = { ...bare, retriever: { topK: 2 } };
    expect(retrieveChunks('shared marker', many, 'en', wide)).toHaveLength(2);
    const strict: ChatConfig = { ...bare, retriever: { coreTokenFloor: 1 } };
    expect(retrieveChunks('shared marker unknown', many, 'en', strict)).toEqual([]);
  });

  it('uses query synonyms for ranking but not for qualification', () => {
    const hits = retrieveChunks('cost', corpus, 'en', config);
    expect(hits.map((entry) => entry.id)).toContain('en:faq:pricing:0');
    const noSynonyms = retrieveChunks('fee', corpus, 'en', bare);
    expect(noSynonyms).toEqual([]);
    const withSynonyms = retrieveChunks('fee', corpus, 'en', {
      ...bare,
      retriever: { synonyms: { fee: ['cost'] } },
    });
    expect(withSynonyms).toEqual([]);
  });

  it('boosts the viewed slug but never rescues a below-floor chunk', () => {
    const preferred = chunk({ id: 'p', slug: 'apple', text: 'shared marker extra extra', heading: 'marker' });
    const other = chunk({ id: 'o', slug: 'other', text: 'shared marker extra extra', heading: 'marker' });
    expect(
      retrieveChunks('shared marker', [other, preferred], 'en', bare, { preferSlug: 'apple' }).map((c) => c.id)
    ).toEqual(['p', 'o']);
    const unrelated = chunk({ id: 'u', slug: 'apple', text: 'private note' });
    expect(
      retrieveChunks('shared marker', [other, unrelated], 'en', bare, { preferSlug: 'apple' }).map((c) => c.id)
    ).toEqual(['o']);
    expect(
      retrieveChunks('shared marker', [other], 'en', bare, { preferSlug: 'missing' }).map((c) => c.id)
    ).toEqual(['o']);
  });

  it('applies kind and slug boosters from config', () => {
    const doc = chunk({ id: 'doc', kind: 'doc', slug: 'a', text: 'shared marker' });
    const faq = chunk({ id: 'faq', kind: 'faq', slug: 'b', text: 'shared marker' });
    expect(retrieveChunks('shared marker', [doc, faq], 'en', bare).map((c) => c.id)).toEqual(['doc', 'faq']);
    const boosted: ChatConfig = { ...bare, retriever: { boosters: { kinds: { faq: 2 } } } };
    expect(retrieveChunks('shared marker', [doc, faq], 'en', boosted).map((c) => c.id)).toEqual(['faq', 'doc']);
    const slugs: ChatConfig = { ...bare, retriever: { boosters: { slugs: { a: 3 } } } };
    expect(retrieveChunks('shared marker', [faq, doc], 'en', slugs).map((c) => c.id)).toEqual(['doc', 'faq']);
  });

  it('uses prior-turn tokens for ranking only', () => {
    const gadgets = chunk({ id: 'g', slug: 'g', text: 'jobs retry' });
    const widgets = chunk({ id: 'w', slug: 'w', text: 'jobs retry gadgets gadgets' });
    const retriever = createRetriever(bare);
    const plain = retriever.retrieve('jobs', [gadgets, widgets], 'en').chunks.map((c) => c.id);
    const withPrior = retriever
      .retrieve('jobs', [gadgets, widgets], 'en', { priorQuery: 'gadgets' })
      .chunks.map((c) => c.id);
    expect(withPrior[0]).toBe('w');
    expect(plain).toHaveLength(2);
    expect(retriever.retrieve('nothing', [gadgets], 'en', { priorQuery: 'jobs' }).chunks).toEqual([]);
  });

  it('does not give the title bonus to generic title tokens', () => {
    const generic = chunk({ id: 'g', title: 'Guide', text: 'filler words here' });
    const real = chunk({ id: 'r', title: 'Other', text: 'filler guide guide here' });
    const plain = createRetriever(bare).retrieve('guide', [generic, real], 'en').chunks.map((c) => c.id);
    const configured = createRetriever({ ...bare, retriever: { genericTitleTokens: ['guide'] } })
      .retrieve('guide', [generic, real], 'en')
      .chunks.map((c) => c.id);
    expect(plain[0]).toBe('g');
    expect(configured[0]).toBe('r');
  });
});

describe('intent shortcuts', () => {
  it('returns the matching chunk for a purely trigger-worded question', () => {
    const result = createRetriever(config).retrieve('who is the founder', corpus, 'en');
    expect(result.shortcut).toBe('about-company');
    expect(result.chunks.map((c) => c.id)).toEqual(['en:about:acme:0']);
  });

  it('does not fire for hybrid questions', () => {
    const result = createRetriever(config).retrieve('who builds widgets', corpus, 'en');
    expect(result.shortcut).toBeNull();
    expect(result.chunks[0]?.id).toBe('en:doc:widgets:0');
  });

  it('does not fire when ranking already found the wanted kind', () => {
    const result = createRetriever(config).retrieve('company', corpus, 'en');
    expect(result.shortcut).toBeNull();
    expect(result.chunks.map((c) => c.kind)).toContain('about');
  });

  it('stays silent when nothing matches its title filter', () => {
    const noMatch: ChatConfig = {
      ...config,
      retriever: {
        shortcuts: [{ id: 's', triggers: ['founder'], kinds: ['about'], titleIncludes: ['nothing'] }],
        // 'founder' is a prefix of 'founded', so keep this shortcut check on exact matching only.
        fallback: { typoTolerance: false, prefixMatching: false },
      },
    };
    const result = createRetriever(noMatch).retrieve('founder', corpus, 'en');
    expect(result.chunks).toEqual([]);
  });
});
