/**
 * The one redactor for credential-shaped text (memory, skills, voice, connector output, a command's
 * output with saved secrets). Every pattern and every known value is matched on the ORIGINAL text, the
 * spans are merged where they overlap or touch, and each merged span is masked once, so one pattern
 * never cuts another's match in half (a key inside a URL's userinfo, a token after `token=`). URL
 * userinfo and assigned values (`password: ...`, `token=...`) are masked whole, their key kept.
 * Renderer-safe: no Node imports.
 */

/** What a span is: a known value (with its label), or something shaped like a secret. */
type Span = { start: number; end: number; label?: string };

const SHAPES: readonly RegExp[] = [
  /-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----/g,
  /\bxpl[a-z]*_[A-Za-z0-9_-]{6,}/g,
  /\b(?:sk|pk|rk)-(?:[A-Za-z0-9]+-)*[A-Za-z0-9_-]{16,}/g,
  /\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}/g,
  /\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}/g,
  /\bgithub_pat_[A-Za-z0-9_]{16,}/g,
  /\bxox[abeprs]-[A-Za-z0-9-]{10,}/g,
  /\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/g,
  /\bAIza[0-9A-Za-z_-]{30,}/g,
  /\bglpat-[A-Za-z0-9_-]{20,}/g,
];
/** A credential after a scheme word: only the credential is masked, the word stays. */
const AFTER = /\b(?:Bearer|Basic|Token)\s+([A-Za-z0-9._~+/=-]{8,})/gid;
/** A value assigned to a secret-sounding key, quoted or up to the next space, `&` or quote: masked whole. */
const ASSIGNED = /\b(?:password|passwd|pwd|secret|client_secret|api[_-]?key|apikey|access[_-]?token|auth[_-]?token|token)\s*[:=]\s*("[^"\n]*"|'[^'\n]*'|[^\s&"',;]+)/gid;
/** A key or signature in a URL's query: the value is masked. */
const QUERY = /[?&](?:key|sig|signature)=([^&\s"']+)/gid;
/** `scheme://user:password@host`: the whole userinfo is masked. */
const USERINFO = /\b[a-z][a-z0-9+.-]*:\/\/([^\s/@:]+:[^\s/@]+)@/gid;

export interface RedactOptions {
  /** What a secret-shaped span becomes (default "[redacted]"). */
  mask?: string;
  /** Known values to hide wherever they appear, each as `[label]` (or `mask` without a label). */
  values?: ReadonlyArray<{ value: string; label?: string }>;
  /** Off: only the known values are hidden, not the shapes. */
  shapes?: boolean;
}

/** Every span to mask in `text`, merged where they overlap or touch, in order. */
export function secretSpans(text: string, options: RedactOptions = {}): Span[] {
  const spans: Span[] = [];
  if (options.shapes !== false) {
    for (const pattern of SHAPES) for (const match of text.matchAll(pattern)) spans.push({ start: match.index!, end: match.index! + match[0].length });
    for (const pattern of [AFTER, ASSIGNED, QUERY, USERINFO]) {
      for (const match of text.matchAll(pattern)) {
        const [start, end] = match.indices![1]!;
        spans.push({ start, end });
      }
    }
  }
  for (const { value, label } of options.values ?? []) {
    if (value.length < 4) continue;
    for (let at = text.indexOf(value); at >= 0; at = text.indexOf(value, at + value.length)) spans.push({ start: at, end: at + value.length, ...label ? { label } : {} });
  }
  spans.sort((a, b) => a.start - b.start || b.end - a.end);
  const merged: Span[] = [];
  for (const span of spans) {
    const last = merged.at(-1);
    if (last && span.start <= last.end) {
      last.end = Math.max(last.end, span.end);
      last.label ??= span.label;
    } else merged.push({ ...span });
  }
  return merged;
}

/** `text` with every secret span masked once. */
export function redactText(text: string, options: RedactOptions = {}): string {
  const mask = options.mask ?? "[redacted]";
  let result = "";
  let at = 0;
  for (const span of secretSpans(text, options)) {
    result += text.slice(at, span.start) + (span.label ? `[${span.label}]` : mask);
    at = span.end;
  }
  return result + text.slice(at);
}
