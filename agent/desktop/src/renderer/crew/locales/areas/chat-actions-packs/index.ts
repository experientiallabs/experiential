import type { PackLocale } from "../../index.js";
import type { ChatActionsPack } from "../chat-actions.js";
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
import { ptbr } from "./pt-br.js";
import { ru } from "./ru.js";
import { th } from "./th.js";
import { tr } from "./tr.js";
import { uk } from "./uk.js";
import { vi } from "./vi.js";
import { zh } from "./zh.js";
import { zhtw } from "./zh-tw.js";

/** Every translated pack of chat thread actions and approval choices, by language. */
export const chatActionsPacksList: Record<PackLocale, ChatActionsPack> = {
  "de": de,
  "es": es,
  "fa": fa,
  "fr": fr,
  "hi": hi,
  "id": id,
  "it": it,
  "ja": ja,
  "ko": ko,
  "pl": pl,
  "pt-br": ptbr,
  "ru": ru,
  "th": th,
  "tr": tr,
  "uk": uk,
  "vi": vi,
  "zh": zh,
  "zh-tw": zhtw,
};
