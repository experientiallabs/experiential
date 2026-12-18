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

/** The shell's text in each translated language, one file per language; every pack spreads its own. */
export const shelluiPacks: Record<Exclude<LocaleCode, "en">, ShelluiPack> = {
  "de": shelluiDe,
  "es": shelluiEs,
  "fa": shelluiFa,
  "fr": shelluiFr,
  "hi": shelluiHi,
  "id": shelluiId,
  "it": shelluiIt,
  "ja": shelluiJa,
  "ko": shelluiKo,
  "pl": shelluiPl,
  "pt-br": shelluiPtBr,
  "ru": shelluiRu,
  "th": shelluiTh,
  "tr": shelluiTr,
  "uk": shelluiUk,
  "vi": shelluiVi,
  "zh": shelluiZh,
  "zh-tw": shelluiZhTw,
};
