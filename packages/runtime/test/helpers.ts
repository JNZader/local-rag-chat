import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseChatConfig } from '../src/core/config.js';
import type { QaChunk } from '../src/core/types.js';

const here = dirname(fileURLToPath(import.meta.url));

export const FIXTURES = join(here, 'fixtures');
export const CONFIG_PATH = join(FIXTURES, 'chat.config.json');
export const CORPUS_PATH = join(FIXTURES, 'corpus.json');

export const config = parseChatConfig(JSON.parse(readFileSync(CONFIG_PATH, 'utf8')));
export const corpus = (JSON.parse(readFileSync(CORPUS_PATH, 'utf8')) as { chunks: QaChunk[] }).chunks;

export function chunk(overrides: Partial<QaChunk> & Pick<QaChunk, 'id' | 'text'>): QaChunk {
  return {
    locale: 'en',
    kind: 'doc',
    slug: 'fixture',
    title: 'Fixture',
    heading: null,
    href: '/fixture',
    citation: 'Fixture',
    ...overrides,
  };
}
