import { en } from "./en.js";
import { de } from "./de.js";
import { es } from "./es.js";
import { fa } from "./fa.js";
import { fr } from "./fr.js";
import { hi } from "./hi.js";
import { id } from "./id.js";
import { it } from "./it.js";
import { ja } from "./ja.js";
import { ko } from "./ko.js";
import { pl } from "./pl.js";
import { ptBr } from "./pt-br.js";
import { ru } from "./ru.js";
import { th } from "./th.js";
import { tr } from "./tr.js";
import { uk } from "./uk.js";
import { vi } from "./vi.js";
import { zh } from "./zh.js";
import { zhTw } from "./zh-tw.js";
import { nl } from "./nl.js";

/** Every key Crew can show. English is the source; each other pack has exactly the same keys (checked by tsc). */
export type MessageKey = keyof typeof en;
/** A pack: every English key, plus the extra plural forms (`.few`, `.many`) its language needs. */
export type Messages = Record<MessageKey, string> & { readonly [plural: `${string}.${"zero" | "two" | "few" | "many"}`]: string };

/** The languages Crew ships, by code, with each language's own name. */
export const LANGUAGES = [
  { code: "en", name: "English" },
  { code: "de", name: "Deutsch" },
  { code: "es", name: "Español" },
  { code: "fr", name: "Français" },
  { code: "it", name: "Italiano" },
  { code: "pt-br", name: "Português (Brasil)" },
  { code: "pl", name: "Polski" },
  { code: "tr", name: "Türkçe" },
  { code: "ru", name: "Русский" },
  { code: "uk", name: "Українська" },
  { code: "fa", name: "فارسی" },
  { code: "hi", name: "हिन्दी" },
  { code: "th", name: "ไทย" },
  { code: "vi", name: "Tiếng Việt" },
  { code: "id", name: "Bahasa Indonesia" },
  { code: "ja", name: "日本語" },
  { code: "ko", name: "한국어" },
  { code: "zh", name: "简体中文" },
  { code: "zh-tw", name: "繁體中文" },
  { code: "nl", name: "Nederlands" },
] as const;
export type LocaleCode = typeof LANGUAGES[number]["code"];
/**
 * The languages an area file (`areas/*.ts`) carries a pack for. Dutch is one flat pack (`nl/`): a key
 * added later goes to `nl/late.ts` beside the area's own packs.
 */
export type PackLocale = Exclude<LocaleCode, "en" | "nl">;
/** "system" follows the computer's language. */
export type LanguagePreference = "system" | LocaleCode;

const packs: Record<LocaleCode, Messages> = { en, de, es, fa, fr, hi, id, it, ja, ko, pl, "pt-br": ptBr, ru, th, tr, uk, vi, zh, "zh-tw": zhTw, nl };

export function isLocaleCode(value: unknown): value is LocaleCode {
  return typeof value === "string" && Object.hasOwn(packs, value);
}
export function isLanguagePreference(value: unknown): value is LanguagePreference {
  return value === "system" || isLocaleCode(value);
}

/** The pack for a BCP 47 tag such as `pt-BR`, `zh-Hant-TW` or `de-AT`; English when none matches. */
export function localeFor(tag: string): LocaleCode {
  const lower = tag.toLowerCase().replace(/_/g, "-");
  if (lower.startsWith("zh")) return /-(hant|tw|hk|mo)\b/.test(lower) ? "zh-tw" : "zh";
  if (lower.startsWith("pt")) return "pt-br";
  const base = lower.split("-")[0] ?? "";
  return isLocaleCode(base) ? base : "en";
}

export function resolveLocale(preference: LanguagePreference, system: string): LocaleCode {
  return preference === "system" ? localeFor(system) : preference;
}

/** Right-to-left languages turn the whole window. */
export function directionOf(locale: LocaleCode): "rtl" | "ltr" {
  return locale === "fa" ? "rtl" : "ltr";
}

export type Vars = Record<string, string | number>;

/**
 * The text for `key` in `locale`, with `{name}` placeholders filled from `vars`. A key ending in
 * `.one`/`.other` is chosen by the `count` variable through the language's plural rules: pass the
 * base key (`usage.runs`) and a `count`.
 */
export function translate(locale: LocaleCode, key: string, vars: Vars = {}): string {
  const pack = packs[locale];
  let chosen = key;
  if (!Object.hasOwn(en, key) && typeof vars.count === "number") {
    const form = new Intl.PluralRules(locale === "pt-br" ? "pt-BR" : locale === "zh-tw" ? "zh-TW" : locale).select(vars.count);
    chosen = Object.hasOwn(pack, `${key}.${form}`) ? `${key}.${form}` : `${key}.other`;
  }
  const text = (pack as Record<string, string>)[chosen] ?? (en as Record<string, string>)[chosen] ?? key;
  return text.replace(/\{(\w+)\}/g, (match, name: string) => {
    const value = vars[name];
    if (value === undefined) return match;
    return typeof value === "number" ? new Intl.NumberFormat(locale === "pt-br" ? "pt-BR" : locale).format(value) : value;
  });
}

/** Every key, for checks over the packs. */
export function messageKeys(): MessageKey[] {
  return Object.keys(en) as MessageKey[];
}
export function packOf(locale: LocaleCode): Messages {
  return packs[locale];
}
