import { describe, expect, it } from 'vitest';
import { type GroundedSource, filterUngroundedLinks, isGroundedHref } from '../src/core/links.js';

const chunks: GroundedSource[] = [
  { href: '/docs/start', title: 'Start', heading: null, citation: 'Start', text: 'Repo https://example.com/repo here.' },
  { href: '/docs/api', title: 'API', heading: 'Auth', citation: 'API — Auth', text: 'Three layers.' },
];

describe('filterUngroundedLinks', () => {
  it('keeps a markdown link whose href is a retrieved source', () => {
    expect(filterUngroundedLinks('See [start](/docs/start).', chunks)).toBe('See [start](/docs/start).');
  });

  it('drops invented links and keeps their labels', () => {
    const out = filterUngroundedLinks('See [start](/docs/start) and [x](https://evil.example/x).', chunks);
    expect(out).toBe('See [start](/docs/start) and x.');
  });

  it('keeps a bare URL only when a chunk contains it exactly', () => {
    const out = filterUngroundedLinks('https://example.com/repo and https://evil.example/a.', chunks);
    expect(out).toContain('https://example.com/repo');
    expect(out).not.toContain('evil.example');
    expect(isGroundedHref('https://example.com', chunks)).toBe(false);
  });

  it('keeps bare bracket paths only when grounded', () => {
    const out = filterUngroundedLinks('See [/docs/api] and [/secret].', chunks);
    expect(out).toContain('[/docs/api]');
    expect(out).not.toContain('/secret');
  });

  it('blocks script schemes and protocol-relative links', () => {
    const out = filterUngroundedLinks('[a](javascript:alert(1)) [b](vbscript:x) [c](//evil.example/a)', chunks);
    expect(out).toBe('a b c');
    expect(isGroundedHref('JaVaScRiPt:alert(1)', chunks)).toBe(false);
    expect(isGroundedHref('java\nscript:alert(1)', chunks)).toBe(false);
    expect(isGroundedHref('vbscript:msgbox(1)', [{ ...chunks[0]!, text: 'quoted vbscript:msgbox(1)' }])).toBe(false);
    expect(isGroundedHref('data:text/html,x', [{ ...chunks[0]!, text: 'data:text/html,x' }])).toBe(false);
  });

  it('treats a trailing slash as the same path', () => {
    expect(isGroundedHref('/docs/start/', chunks)).toBe(true);
  });

  it('accepts configured static paths, exact and with a trailing wildcard', () => {
    const allowed = { allowedPaths: ['/pricing', '/legal/*'] };
    expect(isGroundedHref('/pricing', chunks)).toBe(false);
    expect(isGroundedHref('/pricing', chunks, allowed)).toBe(true);
    expect(isGroundedHref('/pricing/', chunks, allowed)).toBe(true);
    expect(isGroundedHref('/legal/terms', chunks, allowed)).toBe(true);
    expect(isGroundedHref('/legalese', chunks, allowed)).toBe(false);
    expect(filterUngroundedLinks('[p](/pricing) [q](/other)', chunks, allowed)).toBe('[p](/pricing) q');
  });

  it('does not let an allowed prefix authorize a dangerous scheme', () => {
    expect(isGroundedHref('javascript:alert(1)', chunks, { allowedPaths: ['javascript:*'] })).toBe(false);
  });
});
