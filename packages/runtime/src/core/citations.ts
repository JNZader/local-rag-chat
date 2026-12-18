import { refusalText, sentinels } from './config.js';
import type { ChatConfig } from './types.js';

export interface PassageCitationValidation {
  /** Unique 1-based passage IDs cited in order of first appearance. */
  cited: number[];
  /** Cited IDs within 1..chunkCount. */
  valid: number[];
  /** Cited IDs outside 1..chunkCount. */
  invalid: number[];
}

const CODE_SPAN = /`[^`]*`/g;
const PASSAGE_CITE = /\[(\d+)\](?!\()/g;

/**
 * Extracts numeric passage citations like [1] or [2] from an answer,
 * ignoring inline code spans and markdown links like [1](https://...).
 */
export function extractPassageCitations(answer: string): number[] {
  const withoutCode = answer.replace(CODE_SPAN, '');
  const seen = new Set<number>();
  const cited: number[] = [];
  for (const match of withoutCode.matchAll(PASSAGE_CITE)) {
    const id = Number(match[1]);
    if (!Number.isInteger(id) || seen.has(id)) continue;
    seen.add(id);
    cited.push(id);
  }
  return cited;
}

/** Validates numeric passage citations against the retrieved chunk count. */
export function validatePassageCitations(
  answer: string,
  chunkCount: number
): PassageCitationValidation {
  const cited = extractPassageCitations(answer);
  const valid: number[] = [];
  const invalid: number[] = [];
  for (const id of cited) {
    if (id >= 1 && id <= chunkCount) valid.push(id);
    else invalid.push(id);
  }
  return { cited, valid, invalid };
}

/** Strips out-of-range numeric passage citations like [9] when only 3 chunks were retrieved. */
export function filterUngroundedCitations(answer: string, chunkCount: number): string {
  const stripped = answer.replace(PASSAGE_CITE, (full, rawId: string) => {
    const id = Number(rawId);
    return Number.isInteger(id) && id >= 1 && id <= chunkCount ? full : '';
  });
  return stripped
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/ ([.,;:!?])/g, '$1')
    .replace(/[ \t]+$/gm, '')
    .trim();
}

/**
 * Canonical structured-abstention check shared across runtime and evaluation:
 * matches either the configured noEvidence sentinel or the locale's refusal phrase.
 */
export function isStructuredAbstention(
  answer: string,
  config: ChatConfig,
  locale: string
): boolean {
  const trimmed = answer.trim();
  if (!trimmed) return false;
  const marks = sentinels(config);
  if (trimmed === marks.noEvidence) return true;
  const refusal = refusalText(config, locale).trim();
  return refusal.length > 0 && trimmed.includes(refusal);
}
