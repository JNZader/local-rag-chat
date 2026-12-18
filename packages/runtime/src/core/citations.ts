import { refusalText, sentinels } from './config.js';
import { DEFAULT_STOPWORDS } from './defaults.js';
import type { ChatConfig, QaChunk } from './types.js';

export interface PassageCitationValidation {
  /** Unique 1-based passage IDs cited in order of first appearance. */
  cited: number[];
  /** Cited IDs within 1..chunkCount. */
  valid: number[];
  /** Cited IDs outside 1..chunkCount. */
  invalid: number[];
}

export interface SentenceCitationCheck {
  sentence: string;
  passageId: number;
  grounded: boolean;
  overlap: number;
  reason?: 'out-of-range' | 'low-overlap' | 'number-mismatch';
}

export interface CitationGroundingReport {
  checks: SentenceCitationCheck[];
  groundedSentences: number;
  ungroundedSentences: number;
  groundingRate: number;
}

const CODE_TOKEN = /(?:```[\s\S]*?```|~~~[\s\S]*?~~~|(`+)(?!`)[\s\S]*?\1(?!`))/g;
const PASSAGE_CITE = /\[(\d+)\](?!\()/g;
const MD_LINK = /\[([^\]]+)\]\([^)]+\)/g;
const NUMBER_RE = /\b\d[\d.,]*\b/g;
const GROUNDING_STOPWORDS = new Set([
  ...(DEFAULT_STOPWORDS.en ?? []),
  ...(DEFAULT_STOPWORDS.es ?? []),
  'but', 'not', 'can', 'will', 'would', 'could', 'should', 'into', 'onto', 'over', 'under',
  'also', 'just', 'very', 'more', 'most', 'some', 'such', 'than', 'then', 'them', 'they',
  'their', 'there', 'these', 'those', 'been', 'being', 'were',
  'pero', 'mas', 'muy', 'sin', 'esto', 'eso', 'esta', 'este', 'ese', 'esa',
]);

function splitCodeSegments(text: string): Array<{ text: string; isCode: boolean }> {
  const segments: Array<{ text: string; isCode: boolean }> = [];
  let lastIndex = 0;
  for (const match of text.matchAll(CODE_TOKEN)) {
    const start = match.index ?? 0;
    if (start > lastIndex) {
      segments.push({ text: text.slice(lastIndex, start), isCode: false });
    }
    segments.push({ text: match[0], isCode: true });
    lastIndex = start + match[0].length;
  }
  if (lastIndex < text.length) {
    segments.push({ text: text.slice(lastIndex), isCode: false });
  }
  return segments;
}

function stripCode(text: string, replacement = ''): string {
  return text.replace(CODE_TOKEN, replacement);
}

/**
 * Extracts numeric passage citations like [1] or [2] from an answer,
 * ignoring inline code spans and markdown links like [1](https://...).
 */
export function extractPassageCitations(answer: string): number[] {
  const withoutCode = stripCode(answer);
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
  const rebuilt = splitCodeSegments(answer)
    .map(({ text, isCode }) => {
      if (isCode) return text;
      return text
        .replace(PASSAGE_CITE, (full, rawId: string) => {
          const id = Number(rawId);
          return Number.isInteger(id) && id >= 1 && id <= chunkCount ? full : '';
        })
        .replace(/[ \t]{2,}/g, ' ')
        .replace(/ ([.,;:!?])/g, '$1')
        .replace(/[ \t]+(?=\r?\n)/g, '');
    })
    .join('');
  return rebuilt.trim();
}

function groundingTokens(text: string): Set<string> {
  const cleaned = stripCode(text, ' ')
    .replace(MD_LINK, '$1')
    .replace(PASSAGE_CITE, ' ')
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
  const out = new Set<string>();
  for (const word of cleaned.split(/[^\p{L}\p{N}]+/u)) {
    if (word.length < 3 || /^\d+$/.test(word) || GROUNDING_STOPWORDS.has(word)) continue;
    out.add(word);
  }
  return out;
}

function groundingNumbers(text: string): string[] {
  const cleaned = stripCode(text, ' ')
    .replace(MD_LINK, '$1')
    .replace(PASSAGE_CITE, ' ');
  return [...new Set(cleaned.match(NUMBER_RE) ?? [])];
}

/**
 * Deterministic sentence-level citation grounding check: verifies that each
 * cited passage [n] shares lexical/numeric support with the sentence citing it.
 */
export function checkCitationGrounding(
  answer: string,
  chunks: readonly Pick<QaChunk, 'title' | 'heading' | 'text'>[],
  minOverlap = 0.2
): CitationGroundingReport {
  const withoutCode = stripCode(answer);
  const sentences = withoutCode
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.trim())
    .filter(Boolean);
  const chunkCache = chunks.map((chunk) => {
    const blob = `${chunk.title} ${chunk.heading ?? ''} ${chunk.text}`;
    return { tokens: groundingTokens(blob), numbers: new Set(groundingNumbers(blob)) };
  });

  const checks: SentenceCitationCheck[] = [];
  let groundedSentences = 0;
  let ungroundedSentences = 0;

  for (const sentence of sentences) {
    const ids = extractPassageCitations(sentence);
    if (ids.length === 0) continue;
    const sentTokens = groundingTokens(sentence);
    const sentNumbers = groundingNumbers(sentence);
    const citedNumbersUnion = new Set<string>();
    for (const id of ids) {
      if (id >= 1 && id <= chunkCache.length) {
        for (const num of chunkCache[id - 1]!.numbers) citedNumbersUnion.add(num);
      }
    }
    let sentenceGrounded = true;

    for (const id of ids) {
      if (id < 1 || id > chunkCache.length) {
        checks.push({ sentence, passageId: id, grounded: false, overlap: 0, reason: 'out-of-range' });
        sentenceGrounded = false;
        continue;
      }
      const chunk = chunkCache[id - 1]!;
      let matched = 0;
      for (const tok of sentTokens) {
        if (chunk.tokens.has(tok)) matched += 1;
      }
      const overlap = sentTokens.size > 0 ? matched / sentTokens.size : 1;
      const missingNumbers =
        sentNumbers.length > 0 && sentNumbers.some((num) => !citedNumbersUnion.has(num));
      if (missingNumbers) {
        checks.push({ sentence, passageId: id, grounded: false, overlap, reason: 'number-mismatch' });
        sentenceGrounded = false;
      } else if (sentTokens.size > 0 && (matched === 0 || overlap < minOverlap)) {
        checks.push({ sentence, passageId: id, grounded: false, overlap, reason: 'low-overlap' });
        sentenceGrounded = false;
      } else {
        checks.push({ sentence, passageId: id, grounded: true, overlap });
      }
    }
    if (sentenceGrounded) groundedSentences += 1;
    else ungroundedSentences += 1;
  }

  const total = groundedSentences + ungroundedSentences;
  return {
    checks,
    groundedSentences,
    ungroundedSentences,
    groundingRate: total > 0 ? groundedSentences / total : 1,
  };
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
