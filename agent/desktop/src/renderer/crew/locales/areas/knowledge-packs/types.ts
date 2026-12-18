import type { knowledgeEn } from "../knowledge.js";

type Key = keyof typeof knowledgeEn;
/** The base of every plural key (`knowledge.files.pdf` for `knowledge.files.pdf.one`/`.other`). */
type PluralBase = Key extends infer K ? K extends `${infer Base}.other` ? Base : never : never;
/** One language's text for every key of `knowledgeEn`, plus the extra plural forms its language needs. */
export type KnowledgePack = Record<Key, string> & Partial<Record<`${PluralBase}.${"zero" | "two" | "few" | "many"}`, string>>;
