import { asLocale, sentinels } from './config.js';
import { buildQuestion, buildSystemPrompt, safePreferSlug } from './prompt.js';
import { resolveRetriever, type Retriever } from './retrieve.js';
import { tokenizerFromConfig } from './text.js';
import type { ChatConfig, HistoryEntry, PathParser, PreparedTurn, QaChunk } from './types.js';

/** Latest user turn already on screen. The question being sent is not included. */
export function priorQueryFromHistory(entries: readonly HistoryEntry[]): string | null {
  for (let index = entries.length - 1; index >= 0; index -= 1) {
    const entry = entries[index];
    if (entry?.role !== 'user') continue;
    const text = entry.text.trim().slice(0, 300);
    return text.length > 0 ? text : null;
  }
  return null;
}

export interface PrepareTurnInput {
  config: ChatConfig;
  query: string;
  priorQuery?: string | null;
  locale: string;
  path?: string;
  chunks: readonly QaChunk[];
  parsePath?: PathParser;
  /** Reuse a retriever across calls. */
  retriever?: Retriever;
}

/**
 * Gates in order: greeting sentinel, retrieval with the core-token floor, then
 * the grounded system prompt. No model call is needed when the result is
 * "canned". Async: resolves immediately for synchronous retrievers and waits
 * for retrievers whose `retrieve` returns a Promise.
 */
export async function prepareTurn(input: PrepareTurnInput): Promise<PreparedTurn> {
  const { config } = input;
  const locale = asLocale(config, input.locale);
  const retriever = resolveRetriever(config, input.retriever);
  const greetingTokenizer = retriever.tokenizer ?? tokenizerFromConfig(config, locale);
  const marks = sentinels(config);
  if (greetingTokenizer.isGreeting(input.query)) {
    return { kind: 'canned', reason: 'greeting', text: marks.greeting };
  }
  const parsed = input.path && input.parsePath ? input.parsePath(input.path).preferSlug : null;
  const preferSlug = safePreferSlug(parsed);
  const { chunks } = await retriever.retrieve(input.query, input.chunks, locale, {
    preferSlug,
    priorQuery: input.priorQuery ?? null,
  });
  if (chunks.length === 0) {
    return { kind: 'canned', reason: 'no-evidence', text: marks.noEvidence };
  }
  return {
    kind: 'generate',
    system: buildSystemPrompt(config, locale, chunks, preferSlug),
    question: buildQuestion(input.query),
    chunks,
  };
}
