import type { PackLocale } from "../../index.js";
import type { CrewP2Pack } from "../crew-p2.js";
import { de } from "./de.js";
import { es } from "./es.js";
import { fr } from "./fr.js";
import { it } from "./it.js";
import { ptBr } from "./pt-br.js";
import { pl } from "./pl.js";
import { tr } from "./tr.js";
import { ru } from "./ru.js";
import { uk } from "./uk.js";
import { fa } from "./fa.js";
import { hi } from "./hi.js";
import { th } from "./th.js";
import { vi } from "./vi.js";
import { id } from "./id.js";
import { ja } from "./ja.js";
import { ko } from "./ko.js";
import { zh } from "./zh.js";
import { zhTw } from "./zh-tw.js";

export const crewP2PacksList: Record<PackLocale, CrewP2Pack> = {
  "de": de,
  "es": es,
  "fr": fr,
  "it": it,
  "pt-br": ptBr,
  "pl": pl,
  "tr": tr,
  "ru": ru,
  "uk": uk,
  "fa": fa,
  "hi": hi,
  "th": th,
  "vi": vi,
  "id": id,
  "ja": ja,
  "ko": ko,
  "zh": zh,
  "zh-tw": zhTw,
};
