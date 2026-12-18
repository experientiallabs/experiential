/**
 * Custom themes: a JSON file of color token overrides. Only the app's own color tokens may be set,
 * and only to plain color values, so a theme can never load a resource or restyle anything else.
 * Anything else rejects the whole file.
 */

/** The color tokens of `renderer/style.css`, the only names a theme may set. */
export const THEME_TOKENS = [
  "--color-background", "--color-ink", "--color-ink-soft", "--color-muted", "--color-muted-2", "--color-line", "--color-line-strong",
  "--color-line-focus", "--color-surface", "--color-surface-subtle", "--color-hover", "--color-on-ink", "--color-accent",
  "--color-on-accent", "--color-accent-soft", "--color-danger",
] as const;
export type ThemeToken = typeof THEME_TOKENS[number];

export interface CustomTheme {
  name: string;
  tokens: Partial<Record<ThemeToken, string>>;
}

/** A failure the window shows by key (see locales/areas/appearance.ts). */
export class ThemeError extends Error {
  constructor(readonly key: string, readonly vars: Record<string, string> = {}) { super(key); }
}

const MAX_FILE = 16_384;
const NUMBER = String.raw`[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:%|deg)?`;
const SEPARATOR = String.raw`\s*(?:,|\s|/)\s*`;
const FUNCTION = new RegExp(String.raw`^(?:rgba?|hsla?)\(\s*${NUMBER}(?:${SEPARATOR}${NUMBER}){2,3}\s*\)$`, "i");
const HEX = /^#(?:[0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})$/i;

/** True for a hex color, rgb()/rgba()/hsl()/hsla() of plain numbers. */
export function isPlainColor(value: string): boolean {
  return HEX.test(value) || FUNCTION.test(value);
}

/** True for a plain color or `light-dark(<plain>, <plain>)`. */
export function isThemeValue(value: string): boolean {
  const trimmed = value.trim();
  if (trimmed.length === 0 || trimmed.length > 120) return false;
  const pair = /^light-dark\(\s*(.+?)\s*,\s*((?:#|rgb|hsl).+)\s*\)$/i.exec(trimmed);
  if (pair) return isPlainColor(pair[1]!) && isPlainColor(pair[2]!);
  return isPlainColor(trimmed);
}

/** Checks a theme file's text. Throws a ThemeError for anything but a name and known color tokens. */
export function parseTheme(text: string): CustomTheme {
  if (text.length > MAX_FILE) throw new ThemeError("appearance.error.themeTooLarge");
  let value: unknown;
  try { value = JSON.parse(text); } catch { throw new ThemeError("appearance.error.themeNotJson"); }
  return sanitizeTheme(value);
}

export function sanitizeTheme(value: unknown): CustomTheme {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new ThemeError("appearance.error.themeShape");
  const record = value as Record<string, unknown>;
  for (const key of Object.keys(record)) if (key !== "name" && key !== "tokens") throw new ThemeError("appearance.error.themeField", { name: key.slice(0, 40) });
  const name = typeof record.name === "string" ? record.name.replace(/[\p{Cc}\p{Cf}]/gu, "").trim().slice(0, 40) : "";
  const tokens = record.tokens;
  if (!tokens || typeof tokens !== "object" || Array.isArray(tokens)) throw new ThemeError("appearance.error.themeShape");
  const result: Partial<Record<ThemeToken, string>> = {};
  for (const [token, raw] of Object.entries(tokens as Record<string, unknown>)) {
    if (!(THEME_TOKENS as readonly string[]).includes(token)) throw new ThemeError("appearance.error.themeToken", { name: token.slice(0, 40) });
    if (typeof raw !== "string" || !isThemeValue(raw)) throw new ThemeError("appearance.error.themeValue", { name: token });
    result[token as ThemeToken] = raw.trim();
  }
  if (Object.keys(result).length === 0) throw new ThemeError("appearance.error.themeEmpty");
  return { name, tokens: result };
}
