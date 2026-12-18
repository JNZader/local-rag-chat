import { stripThinking } from '../core/assistant-text.js';
import { asLocale } from '../core/config.js';
import { filterUngroundedCitations } from '../core/citations.js';
import { filterUngroundedLinks } from '../core/links.js';
import { prepareTurn } from '../core/prepare.js';
import { sourceList } from '../core/prompt.js';
import { resolveRetriever, type Retriever } from '../core/retrieve.js';
import type { ChatConfig, PathParser, QaChunk, SourceRef } from '../core/types.js';
import type { LocalGenerator } from './contract.js';

const defaultRetrieverCache = new WeakMap<ChatConfig, Retriever>();

function cachedDefaultRetriever(config: ChatConfig): Retriever {
  let retriever = defaultRetrieverCache.get(config);
  if (!retriever) {
    retriever = resolveRetriever(config);
    defaultRetrieverCache.set(config, retriever);
  }
  return retriever;
}

export interface LocalRunResult {
  text: string;
  sources: SourceRef[];
  /** "canned" when no model call was needed (greeting or no evidence). */
  kind: 'canned' | 'generated';
}

export interface RunLocalAnswerInput {
  engine: LocalGenerator;
  config: ChatConfig;
  /** Returns the corpus for a locale. Called per question; cache inside if costly. */
  loadChunks: (locale: string) => Promise<readonly QaChunk[]> | readonly QaChunk[];
  parsePath: PathParser;
  query: string;
  priorQuery: string | null;
  locale: string;
  path: string;
  onToken: (text: string) => void;
  /** Optional custom retriever (defaults to built-in BM25). */
  retriever?: Retriever;
}

/**
 * Retrieval and the system prompt run on the main thread. The worker only
 * sees the already-grounded prompt. Link targets that are not in the chunks
 * (or in `config.links.allowedPaths`) are removed after generation.
 */
export async function runLocalAnswer(input: RunLocalAnswerInput): Promise<LocalRunResult> {
  const { config } = input;
  const locale = asLocale(config, input.locale);
  const chunks = await input.loadChunks(locale);
  const prepared = await prepareTurn({
    config,
    query: input.query,
    priorQuery: input.priorQuery,
    locale,
    path: input.path,
    chunks,
    parsePath: input.parsePath,
    retriever: input.retriever ?? cachedDefaultRetriever(config),
  });

  if (prepared.kind === 'canned') {
    return { text: prepared.text, sources: [], kind: 'canned' };
  }

  const raw = await input.engine.generate({
    system: prepared.system,
    question: prepared.question,
    onToken: input.onToken,
  });
  const citationStyle = config.prompt?.citationStyle ?? 'markdown';
  const usePassageIds = citationStyle === 'passage' || citationStyle === 'both';
  let text = filterUngroundedLinks(stripThinking(raw), prepared.chunks, {
    allowedPaths: config.links?.allowedPaths,
  });
  if (usePassageIds) {
    text = filterUngroundedCitations(text, prepared.chunks.length);
  }
  if (!text.trim()) {
    throw new Error('empty local answer');
  }
  return { text, sources: sourceList(prepared.chunks, usePassageIds), kind: 'generated' };
}
