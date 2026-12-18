import type { sharingEn } from "./sharing.js";
import { sharingPacks1 } from "./sharing-packs-1.js";
import { sharingPacks2 } from "./sharing-packs-2.js";
import { sharingPacks3 } from "./sharing-packs-3.js";
import { sharingPacks4 } from "./sharing-packs-4.js";
import { sharingPacks5 } from "./sharing-packs-5.js";
import { sharingPacks6 } from "./sharing-packs-6.js";
import { sharingPacks7 } from "./sharing-packs-7.js";
import { sharingPacks8 } from "./sharing-packs-8.js";
import { sharingPacks9 } from "./sharing-packs-9.js";

/** One language's text for every key of `sharingEn`, plus the extra plural forms (`.few`, `.many`) its language needs. */
export type SharingPack = Record<keyof typeof sharingEn, string> & { readonly [plural: `${string}.${"zero" | "two" | "few" | "many"}`]: string };
/** Sharing, plugins, backup, bot API, connect and data text in each translated language; every pack spreads its own. */
export const sharingPacks = { ...sharingPacks1, ...sharingPacks2, ...sharingPacks3, ...sharingPacks4, ...sharingPacks5, ...sharingPacks6, ...sharingPacks7, ...sharingPacks8, ...sharingPacks9 };
