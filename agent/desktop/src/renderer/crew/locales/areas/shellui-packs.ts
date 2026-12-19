import type { LocaleCode } from "../index.js";
import type { ShelluiPack } from "./shellui.js";
import { shelluiDe } from "./shellui-de.js";
import { shelluiEs } from "./shellui-es.js";
import { shelluiFa } from "./shellui-fa.js";
import { shelluiFr } from "./shellui-fr.js";
import { shelluiHi } from "./shellui-hi.js";
import { shelluiId } from "./shellui-id.js";
import { shelluiIt } from "./shellui-it.js";
import { shelluiJa } from "./shellui-ja.js";
import { shelluiKo } from "./shellui-ko.js";
import { shelluiPl } from "./shellui-pl.js";
import { shelluiPtBr } from "./shellui-pt-br.js";
import { shelluiRu } from "./shellui-ru.js";
import { shelluiTh } from "./shellui-th.js";
import { shelluiTr } from "./shellui-tr.js";
import { shelluiUk } from "./shellui-uk.js";
import { shelluiVi } from "./shellui-vi.js";
import { shelluiZh } from "./shellui-zh.js";
import { shelluiZhTw } from "./shellui-zh-tw.js";
import { classicPacks } from "./classic-packs.js";
import type { ClassicPack } from "./classic-packs/types.js";

/** The shell's text in each translated language, one file per language, with the classic variant's (`classic-packs`); every pack spreads its own. */
export const shelluiPacks: Record<Exclude<LocaleCode, "en">, ShelluiPack & ClassicPack> = {
  "de": { ...shelluiDe, ...classicPacks["de"] },
  "es": { ...shelluiEs, ...classicPacks["es"] },
  "fa": { ...shelluiFa, ...classicPacks["fa"] },
  "fr": { ...shelluiFr, ...classicPacks["fr"] },
  "hi": { ...shelluiHi, ...classicPacks["hi"] },
  "id": { ...shelluiId, ...classicPacks["id"] },
  "it": { ...shelluiIt, ...classicPacks["it"] },
  "ja": { ...shelluiJa, ...classicPacks["ja"] },
  "ko": { ...shelluiKo, ...classicPacks["ko"] },
  "pl": { ...shelluiPl, ...classicPacks["pl"] },
  "pt-br": { ...shelluiPtBr, ...classicPacks["pt-br"] },
  "ru": { ...shelluiRu, ...classicPacks["ru"] },
  "th": { ...shelluiTh, ...classicPacks["th"] },
  "tr": { ...shelluiTr, ...classicPacks["tr"] },
  "uk": { ...shelluiUk, ...classicPacks["uk"] },
  "vi": { ...shelluiVi, ...classicPacks["vi"] },
  "zh": { ...shelluiZh, ...classicPacks["zh"] },
  "zh-tw": { ...shelluiZhTw, ...classicPacks["zh-tw"] },
};
