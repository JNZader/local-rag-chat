import { describe, expect, it, vi } from 'vitest';
import { createPathParser } from '../src/core/path.js';
import { runLocalAnswer } from '../src/browser/run.js';
import { prepareLocalTurn, priorQueryFromHistory } from '../src/browser/prepare.js';
import { config, corpus } from './helpers.js';

const parsePath = createPathParser({ locales: ['en', 'es'], defaultLocale: 'en', slugSections: ['products'] });

function run(answer: string, overrides: Record<string, unknown> = {}) {
  const generate = vi.fn(async (options: { system: string; question: string; onToken: (t: string) => void }) => {
    options.onToken('x');
    return answer;
  });
  const loadChunks = vi.fn(async () => corpus);
  const promise = runLocalAnswer({
    engine: { generate },
    config,
    loadChunks,
    parsePath,
    query: 'what are widgets',
    priorQuery: null,
    locale: 'en',
    path: '/products/widgets',
    onToken: () => {},
    ...overrides,
  });
  return { promise, generate, loadChunks };
}

describe('runLocalAnswer', () => {
  it('answers canned turns without calling the model', async () => {
    const hello = run('unused', { query: 'hello' });
    await expect(hello.promise).resolves.toEqual({ kind: 'canned', text: 'GREETING_X', sources: [] });
    const none = run('unused', { query: 'zzzzqqqq' });
    await expect(none.promise).resolves.toMatchObject({ kind: 'canned', text: 'NO_EVIDENCE_X' });
    expect(hello.generate).not.toHaveBeenCalled();
    expect(none.generate).not.toHaveBeenCalled();
  });

  it('sends the grounded prompt, strips thinking and filters ungrounded links', async () => {
    const { promise, generate, loadChunks } = run(
      '<think>plan</think>Widgets are components [docs](/products/widgets), [bad](https://evil.example), [terms](/legal/terms).'
    );
    const result = await promise;
    expect(loadChunks).toHaveBeenCalledWith('en');
    expect(generate.mock.calls[0]?.[0]).toMatchObject({ question: expect.stringContaining('what are widgets') });
    expect(generate.mock.calls[0]?.[0].system).toContain('The user is viewing widgets.');
    expect(result.text).toBe('Widgets are components [docs](/products/widgets), bad, [terms](/legal/terms).');
    expect(result.kind).toBe('generated');
    expect(result.sources[0]).toEqual({ title: 'Widgets', href: '/products/widgets', citation: 'Widgets overview' });
  });

  it('streams tokens to the caller', async () => {
    const tokens: string[] = [];
    await run('ok text', { onToken: (t: string) => tokens.push(t) }).promise;
    expect(tokens).toEqual(['x']);
  });

  it('rejects an empty answer so the caller can fall back', async () => {
    await expect(run('<think>only thinking</think>').promise).rejects.toThrow('empty local answer');
  });

  it('propagates engine failures', async () => {
    const failing = runLocalAnswer({
      engine: { generate: async () => { throw new Error('engine down'); } },
      config, loadChunks: () => corpus, parsePath, query: 'what are widgets', priorQuery: null, locale: 'en', path: '/', onToken: () => {},
    });
    await expect(failing).rejects.toThrow('engine down');
  });
});

describe('prepare helpers', () => {
  it('prepareLocalTurn mirrors the core gate pipeline', async () => {
    const turn = await prepareLocalTurn({ config, query: 'what are widgets', locale: 'en', chunks: corpus });
    expect(turn.kind).toBe('generate');
    expect(priorQueryFromHistory([{ role: 'user', text: 'a' }, { role: 'assistant', text: 'b' }])).toBe('a');
  });
});
