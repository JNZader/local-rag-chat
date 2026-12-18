import { describe, expect, it } from 'vitest';
import { createTokenizer, normalize, normalizeWord, tokenizerFromConfig } from '../src/core/text.js';
import { config } from './helpers.js';

describe('tokenizer', () => {
  it('lowercases, strips accents and a plural s, and keeps two-letter tokens', () => {
    const tokenizer = createTokenizer({ stopwords: ['the'] });
    expect(tokenizer.tokenize('The Proyectos de IA — Años')).toEqual(['proyecto', 'de', 'ia', 'ano']);
    expect(normalize('Canción')).toBe('cancion');
    expect(normalizeWord('Clients')).toBe('client');
  });

  it('applies configured stopwords and the minimum length', () => {
    const tokenizer = createTokenizer({ stopwords: ['please'], minTokenLength: 3 });
    expect(tokenizer.tokenize('please tell me ai')).toEqual(['tell']);
  });

  it('expands synonyms at a discount and never duplicates a token', () => {
    const tokenizer = createTokenizer({
      synonyms: { pricing: ['cost', 'fee'], cost: ['pricing'] },
      synonymWeight: 0.5,
    });
    expect(tokenizer.expand(['pricing'], 2)).toEqual([
      { token: 'pricing', weight: 2 },
      { token: 'cost', weight: 1 },
      { token: 'fee', weight: 1 },
    ]);
    expect(tokenizer.expand(['pricing', 'cost']).map((entry) => entry.token)).toEqual([
      'pricing',
      'cost',
      'fee',
    ]);
  });

  it('builds from config: built-in locale stopwords plus consumer ones', () => {
    const enTokenizer = tokenizerFromConfig(config, 'en');
    const esTokenizer = tokenizerFromConfig(config, 'es');
    expect(enTokenizer.tokenize('what is the pricing please')).toEqual(['pricing']);
    expect(esTokenizer.tokenize('qué es el pricing')).toEqual(['pricing']);
  });

  it('can drop the built-in stopwords', () => {
    const tokenizer = tokenizerFromConfig({
      locales: { default: 'en', supported: ['en'] },
      retriever: { replaceDefaultStopwords: true, stopwords: ['zzz'] },
    });
    expect(tokenizer.tokenize('the zzz cat')).toEqual(['the', 'cat']);
  });

  it.each(['hello', 'hi', 'Hello!', '  HEY  ', 'good morning', 'hola', 'buenas tardes'])(
    'accepts greeting-only %j',
    (query) => {
      expect(tokenizerFromConfig(config).isGreeting(query)).toBe(true);
    }
  );

  it.each(['hello widgets', 'widgets', 'what is pricing', '', 'ok'])('rejects %j', (query) => {
    expect(tokenizerFromConfig(config).isGreeting(query)).toBe(false);
  });

  it('accepts consumer greeting words', () => {
    const tokenizer = tokenizerFromConfig({
      locales: { default: 'en', supported: ['en'] },
      greeting: { words: ['howdy'] },
    });
    expect(tokenizer.isGreeting('howdy')).toBe(true);
  });
});
