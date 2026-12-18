import type { LocaleCode } from "../index.js";
import type { KnowledgePack } from "./knowledge-packs/types.js";
import { knowledgeDe } from "./knowledge-packs/de.js";
import { knowledgeEs } from "./knowledge-packs/es.js";
import { knowledgeFa } from "./knowledge-packs/fa.js";
import { knowledgeFr } from "./knowledge-packs/fr.js";
import { knowledgeHi } from "./knowledge-packs/hi.js";
import { knowledgeId } from "./knowledge-packs/id.js";
import { knowledgeIt } from "./knowledge-packs/it.js";
import { knowledgeJa } from "./knowledge-packs/ja.js";
import { knowledgeKo } from "./knowledge-packs/ko.js";
import { knowledgePl } from "./knowledge-packs/pl.js";
import { knowledgePtBr } from "./knowledge-packs/pt-br.js";
import { knowledgeRu } from "./knowledge-packs/ru.js";
import { knowledgeTh } from "./knowledge-packs/th.js";
import { knowledgeTr } from "./knowledge-packs/tr.js";
import { knowledgeUk } from "./knowledge-packs/uk.js";
import { knowledgeVi } from "./knowledge-packs/vi.js";
import { knowledgeZh } from "./knowledge-packs/zh.js";
import { knowledgeZhTw } from "./knowledge-packs/zh-tw.js";

/** The knowledge features' text in each translated language (one file per language); every pack spreads its own. */
export const knowledgePacks: Record<Exclude<LocaleCode, "en">, KnowledgePack> = {
  "de": knowledgeDe, "es": knowledgeEs, "fa": knowledgeFa, "fr": knowledgeFr, "hi": knowledgeHi, "id": knowledgeId, "it": knowledgeIt, "ja": knowledgeJa, "ko": knowledgeKo, "pl": knowledgePl, "pt-br": knowledgePtBr, "ru": knowledgeRu, "th": knowledgeTh, "tr": knowledgeTr, "uk": knowledgeUk, "vi": knowledgeVi, "zh": knowledgeZh, "zh-tw": knowledgeZhTw,
};
