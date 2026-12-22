import { directionOf, localeFor, translate, type LocaleCode, type Vars } from "./index.js";

/** The window's language: the system's, read once when the window opens. */
const current: LocaleCode = typeof navigator === "undefined" ? "en" : localeFor(navigator.language);

export function currentLocale(): LocaleCode { return current; }

/** Marks the document with the window's language and its direction (right to left for Persian). */
export function applyLocale(root: HTMLElement = document.documentElement): void {
  root.lang = current;
  root.dir = directionOf(current);
}

/** Translates in the window's language. */
export function t(key: string, vars?: Vars): string { return translate(current, key, vars); }
