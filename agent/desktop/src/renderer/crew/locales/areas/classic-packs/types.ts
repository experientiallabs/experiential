import type { classicEn } from "../classic.js";
import type { classicSettingsEn } from "../classic-settings.js";

/** One language's text for every classic key, plus the extra plural forms (`.few`, `.many`) it needs. */
export type ClassicPack = Record<keyof typeof classicEn | keyof typeof classicSettingsEn, string> & { readonly [plural: `${string}.${"few" | "many"}`]: string };
