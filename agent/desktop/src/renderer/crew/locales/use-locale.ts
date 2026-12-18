import { useSyncExternalStore } from "react";
import { directionOf, localeFor, translate, type LocaleCode, type Vars } from "./index.js";

/** The window's language. Crew's shell sets it from Settings → Language; it starts from the system's. */
let current: LocaleCode = typeof navigator === "undefined" ? "en" : localeFor(navigator.language);
const listeners = new Set<() => void>();

export function currentLocale(): LocaleCode { return current; }
export function setLocale(locale: LocaleCode): void {
  if (locale === current) return;
  current = locale;
  if (typeof document !== "undefined") {
    document.documentElement.lang = locale;
    document.documentElement.dir = directionOf(locale);
  }
  for (const listener of listeners) listener();
}
/** Translates in the window's current language. Components re-render on a change through `useT`. */
export function t(key: string, vars?: Vars): string { return translate(current, key, vars); }

/** `t` for a component: it re-renders when the language changes. */
export function useT(): typeof t {
  useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => current, () => current);
  return t;
}
