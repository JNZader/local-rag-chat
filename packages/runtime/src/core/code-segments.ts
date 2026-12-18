export interface TextSegment {
  text: string;
  isCode: boolean;
}

/**
 * Splits markdown text into plain-text and code segments (fenced code blocks
 * with 3+ backticks or tildes, and inline code spans with any backtick run
 * length). Unclosed fences extend to EOF as in CommonMark.
 */
export function splitCodeSegments(text: string): TextSegment[] {
  const segments: TextSegment[] = [];
  const len = text.length;
  let plainStart = 0;
  let i = 0;

  const flushPlain = (end: number) => {
    if (end > plainStart) {
      segments.push({ text: text.slice(plainStart, end), isCode: false });
    }
  };

  while (i < len) {
    // Check for a fenced code block at the start of a line.
    if (i === 0 || text[i - 1] === '\n') {
      let indent = 0;
      while (indent < 3 && i + indent < len && text[i + indent] === ' ') indent += 1;
      const fenceStart = i + indent;
      const ch = text[fenceStart];
      if (ch === '`' || ch === '~') {
        let fenceLen = 0;
        while (fenceStart + fenceLen < len && text[fenceStart + fenceLen] === ch) fenceLen += 1;
        if (fenceLen >= 3) {
          let lineEnd = text.indexOf('\n', fenceStart + fenceLen);
          if (lineEnd === -1) lineEnd = len;
          const info = text.slice(fenceStart + fenceLen, lineEnd);
          // CommonMark: backtick fence info strings cannot contain backticks.
          if (ch === '~' || !info.includes('`')) {
            flushPlain(i);
            let pos = lineEnd < len ? lineEnd + 1 : len;
            let blockEnd = len;
            while (pos < len) {
              let nextNl = text.indexOf('\n', pos);
              if (nextNl === -1) nextNl = len;
              const line = text.slice(pos, nextNl).replace(/\r$/, '');
              let closeIndent = 0;
              while (closeIndent < 3 && closeIndent < line.length && line[closeIndent] === ' ') {
                closeIndent += 1;
              }
              let closeLen = 0;
              while (
                closeIndent + closeLen < line.length &&
                line[closeIndent + closeLen] === ch
              ) {
                closeLen += 1;
              }
              if (
                closeLen >= fenceLen &&
                /^[ \t]*$/.test(line.slice(closeIndent + closeLen))
              ) {
                blockEnd = nextNl < len ? nextNl + 1 : len;
                break;
              }
              pos = nextNl < len ? nextNl + 1 : len;
            }
            segments.push({ text: text.slice(i, blockEnd), isCode: true });
            i = blockEnd;
            plainStart = i;
            continue;
          }
        }
      }
    }

    // Check for an inline code span.
    if (text[i] === '`') {
      let tickLen = 0;
      while (i + tickLen < len && text[i + tickLen] === '`') tickLen += 1;
      let search = i + tickLen;
      let closeAt = -1;
      while (search < len) {
        if (text[search] === '`') {
          let run = 0;
          while (search + run < len && text[search + run] === '`') run += 1;
          if (run === tickLen) {
            closeAt = search + run;
            break;
          }
          search += run;
        } else {
          search += 1;
        }
      }
      if (closeAt !== -1) {
        flushPlain(i);
        segments.push({ text: text.slice(i, closeAt), isCode: true });
        i = closeAt;
        plainStart = i;
        continue;
      }
      i += tickLen;
      continue;
    }

    i += 1;
  }

  flushPlain(len);
  return segments;
}

export function stripCodeSegments(text: string, replacement = ''): string {
  return splitCodeSegments(text)
    .map((segment) => (segment.isCode ? replacement : segment.text))
    .join('');
}
