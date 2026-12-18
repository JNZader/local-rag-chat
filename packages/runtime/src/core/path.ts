import type { PathContext, PathParser, PathRulesConfig } from './types.js';

export interface PathParserOptions extends PathRulesConfig {
  locales: readonly string[];
  defaultLocale: string;
}

/**
 * Builds a parser for URL paths shaped like `/<locale>/<section>/<slug>`.
 * The locale prefix is optional; sections not listed in `slugSections` resolve
 * to kind "site" with no preferred slug.
 */
export function createPathParser(options: PathParserOptions): PathParser {
  const usePrefix = options.localePrefix ?? true;
  const sections = new Set(options.slugSections ?? []);
  return (pathname: string): PathContext => {
    const path = pathname.split(/[?#]/, 1)[0] ?? '';
    const segments = path.split('/').filter(Boolean);
    const first = segments[0];
    const prefixed = usePrefix && first !== undefined && options.locales.includes(first) ? first : null;
    const locale = prefixed ?? options.defaultLocale;
    const rest = prefixed ? segments.slice(1) : segments;
    const section = rest[0];
    const slug = rest[1];
    if (section !== undefined && slug !== undefined && sections.has(section)) {
      return { locale, preferSlug: slug, kind: section };
    }
    return { locale, preferSlug: null, kind: 'site' };
  };
}
