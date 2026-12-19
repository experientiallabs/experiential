import type { LocaleCode } from "../index.js";
import type { ClassicPack } from "./classic-packs/types.js";
import { classicDe } from "./classic-packs/de.js";
import { classicEs } from "./classic-packs/es.js";
import { classicFa } from "./classic-packs/fa.js";
import { classicFr } from "./classic-packs/fr.js";
import { classicHi } from "./classic-packs/hi.js";
import { classicId } from "./classic-packs/id.js";
import { classicIt } from "./classic-packs/it.js";
import { classicJa } from "./classic-packs/ja.js";
import { classicKo } from "./classic-packs/ko.js";
import { classicPl } from "./classic-packs/pl.js";
import { classicPtBr } from "./classic-packs/pt-br.js";
import { classicRu } from "./classic-packs/ru.js";
import { classicTh } from "./classic-packs/th.js";
import { classicTr } from "./classic-packs/tr.js";
import { classicUk } from "./classic-packs/uk.js";
import { classicVi } from "./classic-packs/vi.js";
import { classicZh } from "./classic-packs/zh.js";
import { classicZhTw } from "./classic-packs/zh-tw.js";

/** The classic variant's text in each translated language, one file per language; the shell's packs spread it. */
export const classicPacks: Record<Exclude<LocaleCode, "en">, ClassicPack> = {
  "de": classicDe,
  "es": classicEs,
  "fa": classicFa,
  "fr": classicFr,
  "hi": classicHi,
  "id": classicId,
  "it": classicIt,
  "ja": classicJa,
  "ko": classicKo,
  "pl": classicPl,
  "pt-br": classicPtBr,
  "ru": classicRu,
  "th": classicTh,
  "tr": classicTr,
  "uk": classicUk,
  "vi": classicVi,
  "zh": classicZh,
  "zh-tw": classicZhTw,
};
