/** Cloud sessions' text in each translated language (Dutch in nl/late.ts); the packs live in cloud-packs-1..4.ts. */
import type { PackLocale } from "../index.js";
import type { cloudEn } from "./cloud.js";
import { cloudPacks1 } from "./cloud-packs-1.js";
import { cloudPacks2 } from "./cloud-packs-2.js";
import { cloudPacks3 } from "./cloud-packs-3.js";
import { cloudPacks4 } from "./cloud-packs-4.js";

/** One language's text for every key of `cloudEn`, plus the extra plural forms (`.few`, `.many`) its language needs. */
export type CloudPack = Record<keyof typeof cloudEn, string> & { readonly [plural: `${string}.${"few" | "many"}`]: string };

export const cloudPacks: Record<PackLocale, CloudPack> = { ...cloudPacks1, ...cloudPacks2, ...cloudPacks3, ...cloudPacks4 };
