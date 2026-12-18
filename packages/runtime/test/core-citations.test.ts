import { describe, expect, it, vi } from 'vitest';
import { runLocalAnswer } from '../src/browser/run.js';
import {
  extractPassageCitations,
  filterUngroundedCitations,
  isStructuredAbstention,
  validatePassageCitations,
} from '../src/core/citations.js';
import { refusalText } from '../src/core/config.js';
import { createPathParser } from '../src/core/path.js';
import { buildSystemPrompt, sourceList } from '../src/core/prompt.js';
import type { ChatConfig } from '../src/core/types.js';
import { config, corpus } from './helpers.js';

describe('passage citations & structured abstention', () => {
  it('extractPassageCitations ignores code spans and markdown links', () => {
    const answer = 'Widgets ship with a CLI [1] and HTTP API [2]. See [1](https://example.com) and `[99]`.';
    expect(extractPassageCitations(answer)).toEqual([1, 2]);
  });

  it('validatePassageCitations separates valid and out-of-range IDs', () => {
    const result = validatePassageCitations('Supported [1] and hallucinated [5] and [0].', 2);
    expect(result).toEqual({ cited: [1, 5, 0], valid: [1], invalid: [5, 0] });
  });

  it('filterUngroundedCitations removes out-of-range passage IDs cleanly', () => {
    const cleaned = filterUngroundedCitations('Widgets have a CLI [1] and magic [9].', 2);
    expect(cleaned).toBe('Widgets have a CLI [1] and magic.');
  });

  it('buildSystemPrompt includes passageId and passage rule when citationStyle is passage or both', () => {
    const passageConfig: ChatConfig = {
      ...config,
      prompt: { ...config.prompt, citationStyle: 'passage' },
    };
    const prompt = buildSystemPrompt(passageConfig, 'en', corpus.slice(0, 2), null);
    expect(prompt).toContain('numeric passageId');
    expect(prompt).toContain('"passageId":1');
    expect(prompt).toContain('"passageId":2');

    expect(sourceList(corpus.slice(0, 1), true)[0]?.passageId).toBe(1);
    expect(sourceList(corpus.slice(0, 1))[0]?.passageId).toBeUndefined();
  });

  it('runLocalAnswer filters ungrounded passage citations and attaches passageId to sources', async () => {
    const passageConfig: ChatConfig = {
      ...config,
      prompt: { ...config.prompt, citationStyle: 'both' },
    };
    const generate = vi.fn(async () => 'Widgets have a CLI [1] and bogus [7].');
    const result = await runLocalAnswer({
      engine: { generate },
      config: passageConfig,
      loadChunks: () => corpus,
      parsePath: createPathParser({ locales: config.locales.supported, defaultLocale: 'en' }),
      query: 'what are widgets',
      priorQuery: null,
      locale: 'en',
      path: '/',
      onToken: () => {},
    });
    expect(result.kind).toBe('generated');
    expect(result.text).toBe('Widgets have a CLI [1] and bogus.');
    expect(result.sources[0]?.passageId).toBe(1);
  });

  it('isStructuredAbstention matches both noEvidence sentinel and locale refusal wording', () => {
    expect(isStructuredAbstention('NO_EVIDENCE_X', config, 'en')).toBe(true);
    expect(isStructuredAbstention(refusalText(config, 'en'), config, 'en')).toBe(true);
    expect(isStructuredAbstention('Widgets ship with a CLI [1].', config, 'en')).toBe(false);
  });
});
