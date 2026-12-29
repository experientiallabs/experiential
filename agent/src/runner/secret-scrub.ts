/** Credential-shaped text, removed from shared files and from tool details shown in the chat. Renderer-safe: no Node imports. */
const SECRET_PATTERNS: readonly RegExp[] = [
  /-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----/g,
  /\bxpl(?:admin)?_[A-Za-z0-9_-]{12,}/g,
  /\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}/g,
  /\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}/g,
  /\bgithub_pat_[A-Za-z0-9_]{30,}/g,
  /\bxox[abeprs]-[A-Za-z0-9-]{10,}/g,
  /\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/g,
  /\bAIza[0-9A-Za-z_-]{35}\b/g,
  /\b(?:sk|rk|pk)_live_[A-Za-z0-9]{16,}/g,
  /\bglpat-[A-Za-z0-9_-]{20,}/g,
  /\bBearer\s+[A-Za-z0-9._~+/-]{24,}=*/g,
];
export const SECRET_PLACEHOLDER = "[secret removed]";

/** The text with every credential-shaped run replaced, and how many were found. */
export function scrubSecrets(text: string): { text: string; count: number } {
  let count = 0;
  let result = text;
  for (const pattern of SECRET_PATTERNS) result = result.replace(pattern, () => { count += 1; return SECRET_PLACEHOLDER; });
  return { text: result, count };
}


/** Characters a token-shaped credential is made of; a run of them at the end of a delta may still grow. */
const TOKEN_CHAR = /[A-Za-z0-9_.~+/=-]/;
/** The most text a stream holds back; a longer unfinished run is written so nothing waits without bound. */
export const MAX_HELD_STREAM_CHARS = 8192;

/**
 * How much of streamed text can be written now without cutting a credential in two. The rest (a
 * trailing token-shaped run, a `Bearer ` waiting for its token, or an unfinished private key block)
 * could still become a credential when the next delta arrives, so the stream holds it until then or
 * until the stream ends.
 */
export function streamSafeLength(text: string): number {
  // Walk back over the trailing token run (an anchored regex would rescan from every start: quadratic on long text).
  const floor = Math.max(0, text.length - MAX_HELD_STREAM_CHARS);
  let cut = text.length;
  while (cut > floor && TOKEN_CHAR.test(text[cut - 1] ?? "")) cut -= 1;
  const bearer = /\bBearer\s+$/.exec(text.slice(0, cut));
  if (bearer) cut = bearer.index;
  const begin = text.lastIndexOf("-----BEGIN");
  if (begin >= 0 && begin < cut) {
    // Judged by what would be written: an END line the cut splits leaves the key unfinished there.
    const block = text.slice(begin, cut);
    // A header still being written, up to and including its closing dashes.
    const headerSoFar = /^-----BEGIN(?: [A-Z ]*-{0,4})?$/.test(block);
    const unfinishedKey = /^-----BEGIN [A-Z ]*PRIVATE KEY-----/.test(block) && !/-----END [A-Z ]*PRIVATE KEY-----/.test(block);
    if (headerSoFar || unfinishedKey) cut = begin;
  }
  cut = Math.max(cut, text.length - MAX_HELD_STREAM_CHARS);
  // Never divide a credential already complete in the text: the cut moves to the start of any match it falls inside.
  for (let moved = true; moved;) {
    moved = false;
    for (const pattern of SECRET_PATTERNS) {
      for (const match of text.matchAll(pattern)) {
        if (match.index < cut && match.index + match[0].length > cut) { cut = match.index; moved = true; }
      }
    }
  }
  return cut;
}
