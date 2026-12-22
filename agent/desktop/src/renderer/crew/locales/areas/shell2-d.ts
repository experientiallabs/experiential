/** English text of a bot's Library tab and the every-bot library dialog. Per-language packs below (Dutch in nl/late.ts). */
import type { PackLocale } from "../index.js";

export const shell2DEn = {
  "shell2.library.tab": "Library",
  "shell2.library.every": "Every bot's library",
} as const;

type Pack = Record<keyof typeof shell2DEn, string>;
const pack = (values: readonly string[]): Pack => Object.fromEntries(Object.keys(shell2DEn).map((key, index) => [key, values[index]!])) as Pack;

/** The same keys in every other language Crew ships, in the order of `shell2DEn`. */
export const shell2DPacks: Record<PackLocale, Pack> = {
  "de": pack(["Bibliothek", "Bibliothek aller Bots"]),
  "es": pack(["Biblioteca", "Biblioteca de todos los bots"]),
  "fa": pack(["کتابخانه", "کتابخانهٔ همهٔ بات‌ها"]),
  "fr": pack(["Bibliothèque", "Bibliothèque de tous les bots"]),
  "hi": pack(["लाइब्रेरी", "हर बॉट की लाइब्रेरी"]),
  "id": pack(["Pustaka", "Pustaka semua bot"]),
  "it": pack(["Libreria", "Libreria di tutti i bot"]),
  "ja": pack(["ライブラリ", "すべてのボットのライブラリ"]),
  "ko": pack(["라이브러리", "모든 봇의 라이브러리"]),
  "pl": pack(["Biblioteka", "Biblioteka wszystkich botów"]),
  "pt-br": pack(["Biblioteca", "Biblioteca de todos os bots"]),
  "ru": pack(["Библиотека", "Библиотека всех ботов"]),
  "th": pack(["คลัง", "คลังของบอททุกตัว"]),
  "tr": pack(["Kitaplık", "Tüm botların kitaplığı"]),
  "uk": pack(["Бібліотека", "Бібліотека всіх ботів"]),
  "vi": pack(["Thư viện", "Thư viện của mọi bot"]),
  "zh": pack(["资料库", "所有机器人的资料库"]),
  "zh-tw": pack(["資料庫", "所有機器人的資料庫"]),
};
