import { splitCodeSegments } from './code-segments.js';
import type { LinkConfig } from './types.js';

export interface GroundedSource {
  href: string;
  text: string;
  citation: string;
  title: string;
  heading: string | null;
}

export interface LinkFilterOptions {
  /** Static paths that are valid link targets even when no chunk mentions them. */
  allowedPaths?: readonly string[];
}

const BARE_BRACKET = /\[(\/[^\]\s]+)\]/g;
const BARE_URL = /\bhttps?:\/\/[^\s<>\)\]]+/g;
const KEPT_LINK = /⟦L(\d+)⟧/g;

function normalizeRef(value: string): string {
  const trimmed = value.trim().replace(/[.,;:!?]+$/g, '');
  if (trimmed.length > 1 && trimmed.endsWith('/')) return trimmed.slice(0, -1);
  return trimmed;
}

/** Schemes that must never survive, including ones a partial denylist would miss. */
const BLOCKED_SCHEME = /^(?:javascript|data|vbscript):/i;

function compactHref(href: string): string {
  let compact = '';
  for (const char of href) {
    const code = char.charCodeAt(0);
    if (code <= 31 || code === 127 || /\s/u.test(char)) continue;
    compact += char;
  }
  return compact;
}

/** Only http(s) and same-site paths may become links. */
function isNavigableHref(href: string): boolean {
  const compact = compactHref(href);
  if (!compact || BLOCKED_SCHEME.test(compact)) return false;
  if (compact.startsWith('/') && !compact.startsWith('//')) return true;
  return /^https?:\/\//i.test(compact);
}

function boundedIncludes(blob: string, needle: string): boolean {
  if (!needle) return false;
  let from = 0;
  while (from < blob.length) {
    const at = blob.indexOf(needle, from);
    if (at < 0) return false;
    const next = blob.charAt(at + needle.length);
    if (!next || !/[A-Za-z0-9/_#?=&.-]/.test(next)) return true;
    from = at + 1;
  }
  return false;
}

function matchesAllowedPath(norm: string, allowed: readonly string[]): boolean {
  for (const entry of allowed) {
    if (entry.endsWith('*')) {
      const prefix = entry.slice(0, -1);
      if (prefix.length > 0 && norm.startsWith(prefix)) return true;
      continue;
    }
    if (normalizeRef(entry) === norm) return true;
  }
  return false;
}

export function isGroundedHref(
  href: string,
  chunks: readonly GroundedSource[],
  options: LinkFilterOptions = {}
): boolean {
  const norm = normalizeRef(href);
  if (!isNavigableHref(norm)) return false;
  if (options.allowedPaths && matchesAllowedPath(norm, options.allowedPaths)) return true;
  for (const chunk of chunks) {
    if (normalizeRef(chunk.href) === norm) return true;
    const blob = [chunk.text, chunk.citation, chunk.title, chunk.heading ?? ''].join('\n');
    if (boundedIncludes(blob, href) || boundedIncludes(blob, norm)) return true;
  }
  return false;
}

interface ParsedMarkdownLink {
  start: number;
  end: number;
  full: string;
  label: string;
  href: string;
}

/**
 * CommonMark-aware inline markdown link scanner. Handles nested brackets in
 * link text, leading/trailing whitespace inside (...), angle-bracket
 * destinations <...>, balanced parentheses in destinations, and optional titles.
 */
function parseMarkdownLinkAt(text: string, start: number): ParsedMarkdownLink | null {
  if (text[start] !== '[') return null;
  if (start > 0 && text[start - 1] === '\\') return null;
  const len = text.length;

  // Scan balanced label brackets [...]
  let depth = 0;
  let i = start;
  let labelEnd = -1;
  while (i < len) {
    const ch = text[i];
    if (ch === '\\' && i + 1 < len) {
      i += 2;
      continue;
    }
    if (ch === '[') depth += 1;
    else if (ch === ']') {
      depth -= 1;
      if (depth === 0) {
        labelEnd = i;
        break;
      }
    }
    i += 1;
  }
  if (labelEnd < 0 || labelEnd === start + 1) return null;
  if (text[labelEnd + 1] !== '(') return null;

  let pos = labelEnd + 2;
  while (pos < len && /[ \t\r\n]/.test(text[pos]!)) pos += 1;
  if (pos >= len) return null;

  let href = '';
  if (text[pos] === '<') {
    pos += 1;
    const destStart = pos;
    while (pos < len && text[pos] !== '>' && text[pos] !== '\n') {
      if (text[pos] === '\\' && pos + 1 < len) {
        pos += 2;
        continue;
      }
      pos += 1;
    }
    if (pos >= len || text[pos] !== '>') return null;
    href = text.slice(destStart, pos);
    pos += 1;
  } else {
    const destStart = pos;
    let parenDepth = 0;
    while (pos < len) {
      const ch = text[pos]!;
      if (ch === '\\' && pos + 1 < len) {
        pos += 2;
        continue;
      }
      if (/[ \t\r\n]/.test(ch)) break;
      if (ch === '(') {
        parenDepth += 1;
      } else if (ch === ')') {
        if (parenDepth === 0) break;
        parenDepth -= 1;
      }
      pos += 1;
    }
    href = text.slice(destStart, pos);
    if (!href) return null;
  }

  // Optional whitespace and optional title ("...", '...', (...)) before closing ')'
  const afterDest = pos;
  while (pos < len && /[ \t\r\n]/.test(text[pos]!)) pos += 1;
  if (pos < len && text[pos] !== ')') {
    // Title must be separated by whitespace after destination.
    if (pos === afterDest) return null;
    const quote = text[pos];
    if (quote === '"' || quote === "'" || quote === '(') {
      const closeQuote = quote === '(' ? ')' : quote;
      pos += 1;
      while (pos < len && text[pos] !== closeQuote) {
        if (text[pos] === '\\' && pos + 1 < len) {
          pos += 2;
          continue;
        }
        pos += 1;
      }
      if (pos >= len || text[pos] !== closeQuote) return null;
      pos += 1;
      while (pos < len && /[ \t\r\n]/.test(text[pos]!)) pos += 1;
    } else {
      return null;
    }
  }
  if (pos >= len || text[pos] !== ')') return null;

  const end = pos + 1;
  return {
    start,
    end,
    full: text.slice(start, end),
    label: text.slice(start + 1, labelEnd),
    href,
  };
}

function replaceMarkdownLinks(
  text: string,
  replacer: (link: ParsedMarkdownLink) => string
): string {
  let out = '';
  let i = 0;
  while (i < text.length) {
    if (text[i] === '[') {
      const parsed = parseMarkdownLinkAt(text, i);
      if (parsed) {
        out += replacer(parsed);
        i = parsed.end;
        continue;
      }
    }
    out += text[i];
    i += 1;
  }
  return out;
}

function tidyPlainSegment(text: string): string {
  return text
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/[ \t]+(?=\r?\n)/g, '')
    .replace(/\n{3,}/g, '\n\n');
}

/**
 * Keep markdown links, bare URLs and [/path] citations only when the target
 * is a retrieved href, appears in the chunk text, or is an allowed static
 * path. Invented targets lose the link and keep the label, if any.
 * Code spans and fenced code blocks are preserved verbatim.
 */
export function filterUngroundedLinks(
  answer: string,
  chunks: readonly GroundedSource[],
  options: LinkFilterOptions | LinkConfig = {}
): string {
  const grounded = (href: string) => isGroundedHref(href, chunks, options);

  const processed = splitCodeSegments(answer)
    .map(({ text, isCode }) => {
      if (isCode) return text;
      const kept: string[] = [];
      const withoutMarkdown = replaceMarkdownLinks(text, (link) => {
        if (!grounded(link.href)) return link.label;
        const token = `⟦L${kept.length}⟧`;
        kept.push(link.full);
        return token;
      });
      const withoutBarePaths = withoutMarkdown.replace(BARE_BRACKET, (full, href: string) =>
        grounded(href) ? full : ''
      );
      const withoutUrls = withoutBarePaths.replace(BARE_URL, (url) => {
        const cleaned = url.replace(/[.,;:!?]+$/g, '');
        return grounded(cleaned) ? url : '';
      });
      const restored = withoutUrls.replace(KEPT_LINK, (_m, index: string) => kept[Number(index)] ?? '');
      // Defense-in-depth: strip any remaining markdown link targeting a blocked scheme.
      const hardened = replaceMarkdownLinks(restored, (link) =>
        isNavigableHref(normalizeRef(link.href)) ? link.full : link.label
      );
      return tidyPlainSegment(hardened);
    })
    .join('');

  return processed.trim();
}
