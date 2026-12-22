import type { PackLocale } from "../index.js";
import type { teamsEn } from "./teams.js";
import { teamsLivePacks, type TeamsLivePack } from "./teams-live.js";
import { pack as xde } from "./teams-packs-de.js";
import { pack as xes } from "./teams-packs-es.js";
import { pack as xfa } from "./teams-packs-fa.js";
import { pack as xfr } from "./teams-packs-fr.js";
import { pack as xhi } from "./teams-packs-hi.js";
import { pack as xid } from "./teams-packs-id.js";
import { pack as xit } from "./teams-packs-it.js";
import { pack as xja } from "./teams-packs-ja.js";
import { pack as xko } from "./teams-packs-ko.js";
import { pack as xpl } from "./teams-packs-pl.js";
import { pack as xptbr } from "./teams-packs-pt-br.js";
import { pack as xru } from "./teams-packs-ru.js";
import { pack as xth } from "./teams-packs-th.js";
import { pack as xtr } from "./teams-packs-tr.js";
import { pack as xuk } from "./teams-packs-uk.js";
import { pack as xvi } from "./teams-packs-vi.js";
import { pack as xzh } from "./teams-packs-zh.js";
import { pack as xzhtw } from "./teams-packs-zh-tw.js";

/** One language's text for every key of `teamsEn`, plus the extra plural forms (`.few`, `.many`) its language needs. */
export type TeamsPack = Record<keyof typeof teamsEn, string> & { readonly [plural: `${string}.${"few" | "many"}`]: string };
/** The teams area's own text in each translated language. */
const ownPacks: Record<PackLocale, TeamsPack> = {
  "de": xde,
  "es": xes,
  "fa": xfa,
  "fr": xfr,
  "hi": xhi,
  "id": xid,
  "it": xit,
  "ja": xja,
  "ko": xko,
  "pl": xpl,
  "pt-br": xptbr,
  "ru": xru,
  "th": xth,
  "tr": xtr,
  "uk": xuk,
  "vi": xvi,
  "zh": xzh,
  "zh-tw": xzhtw,
};
/** The teams area's text in each translated language, with the live line's (teams-live.ts); every pack spreads its own. */
export const teamsPacks = Object.fromEntries(Object.entries(ownPacks).map(([code, pack]) => [code, { ...pack, ...teamsLivePacks[code as PackLocale] }])) as Record<PackLocale, TeamsPack & TeamsLivePack>;
