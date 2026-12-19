import type { voiceEn } from "./voice.js";
import { voicePacks1 } from "./voice-packs-1.js";
import { voicePacks2 } from "./voice-packs-2.js";
import { voicePacks3 } from "./voice-packs-3.js";
import { voicePacks4 } from "./voice-packs-4.js";
import { voicePacks5 } from "./voice-packs-5.js";
import { voicePacks6 } from "./voice-packs-6.js";
import { voicePacks7 } from "./voice-packs-7.js";
import { voicePacks8 } from "./voice-packs-8.js";
import { voicePacks9 } from "./voice-packs-9.js";
import { mediaUiPacks } from "./media-ui.js";

/** One language's text for every key of `voiceEn`, plus the extra plural forms (`.few`, `.many`) its language needs. */
export type VoicePack = Record<keyof typeof voiceEn, string> & { readonly [plural: `${string}.${"few" | "many"}`]: string };
/** Voice, media, meeting notes, local apps and assignments in each translated language; every pack spreads its own. */
const translated = { ...voicePacks1, ...voicePacks2, ...voicePacks3, ...voicePacks4, ...voicePacks5, ...voicePacks6, ...voicePacks7, ...voicePacks8, ...voicePacks9 };
/** Each language's voice pack with its media screens' text (`media-ui.ts`). */
export const voicePacks = Object.fromEntries(Object.entries(translated).map(([code, pack]) => [code, { ...pack, ...mediaUiPacks[code as keyof typeof mediaUiPacks] }])) as
  { [Code in keyof typeof translated]: VoicePack & (typeof mediaUiPacks)[Code] };
