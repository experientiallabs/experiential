import type { automationsBaseEn } from "./automations.js";
import { automationsUiPacks } from "./automations-ui.js";
import { crewP2Packs } from "./crew-p2.js";
import { automationsPacks1 } from "./automations-packs-1.js";
import { automationsPacks2 } from "./automations-packs-2.js";
import { automationsPacks3 } from "./automations-packs-3.js";
import { automationsPacks4 } from "./automations-packs-4.js";
import { automationsPacks5 } from "./automations-packs-5.js";
import { automationsPacks6 } from "./automations-packs-6.js";
import { automationsPacks7 } from "./automations-packs-7.js";
import { automationsPacks8 } from "./automations-packs-8.js";
import { automationsPacks9 } from "./automations-packs-9.js";

/** One language's text for every key of `automationsEn`, plus the extra plural forms (`.few`, `.many`) its language needs. */
export type AutomationsPack = Record<keyof typeof automationsBaseEn, string> & { readonly [plural: `${string}.${"few" | "many"}`]: string };
/** The Automations area's text in each translated language; every pack spreads its own. */
const basePacks = { ...automationsPacks1, ...automationsPacks2, ...automationsPacks3, ...automationsPacks4, ...automationsPacks5,
  ...automationsPacks6, ...automationsPacks7, ...automationsPacks8, ...automationsPacks9 };
export const automationsPacks = Object.fromEntries(Object.entries(basePacks).map(([code, pack]) =>
  [code, { ...pack, ...automationsUiPacks[code as keyof typeof automationsUiPacks], ...crewP2Packs[code as keyof typeof crewP2Packs] }])) as { [Code in keyof typeof basePacks]: (typeof basePacks)[Code] & (typeof automationsUiPacks)[Code] & (typeof crewP2Packs)[Code] };
