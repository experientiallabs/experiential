/**
 * Removes secrets from text before a workflow or a run's output is written to disk: provider keys,
 * bearer tokens, private key blocks and secret-looking assignments. Pure; shared with the renderer.
 */

export const REDACTED = "[redacted]";

const PATTERNS: readonly RegExp[] = [
  /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----/g,
  /\b(?:sk|pk|rk)-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}/g,
  /\bxpl_[A-Za-z0-9_-]{16,}/g,
  /\bgh[pousr]_[A-Za-z0-9]{20,}/g,
  /\bgithub_pat_[A-Za-z0-9_]{20,}/g,
  /\bxox[abposr]-[A-Za-z0-9-]{10,}/g,
  /\bAKIA[0-9A-Z]{16}\b/g,
  /\bAIza[0-9A-Za-z_-]{30,}/g,
  /\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}/g,
];
/** `Authorization: Bearer x`, `token=x`, `"api_key": "x"`, `PASSWORD=x`: keeps the name, hides the value. */
const BEARER = /\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}/gi;
const ASSIGNED = /((?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|passwd|client[_-]?secret|token)["']?\s*[:=]\s*["']?)([^\s"'&,;]{6,})/gi;
/** Credentials in a URL: `https://user:pass@host`. */
const URL_CREDENTIALS = /(https?:\/\/[^/\s:@]+:)[^@\s/]+@/gi;

export function scrubText(text: string): string {
  let result = text;
  for (const pattern of PATTERNS) result = result.replace(pattern, REDACTED);
  return result
    .replace(BEARER, (_match, scheme: string) => `${scheme} ${REDACTED}`)
    .replace(ASSIGNED, (match, name: string, value: string) => value === REDACTED ? match : `${name}${REDACTED}`)
    .replace(URL_CREDENTIALS, `$1${REDACTED}@`);
}

/** Every string inside a JSON-shaped value, scrubbed; keys stay as they are. */
export function scrubValue<T>(value: T): T {
  if (typeof value === "string") return scrubText(value) as T;
  if (Array.isArray(value)) return value.map((item) => scrubValue(item)) as T;
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, scrubValue(item)])) as T;
  }
  return value;
}
