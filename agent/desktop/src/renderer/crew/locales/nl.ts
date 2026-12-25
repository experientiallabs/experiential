import type { Messages } from "./index.js";
import { en } from "./en.js";
import { nlLate } from "./nl/late.js";
import { nlLate2 } from "./nl/late-2.js";
import { nlPart1 } from "./nl/part-1.js";
import { nlPart2 } from "./nl/part-2.js";
import { nlPart3 } from "./nl/part-3.js";
import { nlPart4 } from "./nl/part-4.js";
import { nlPart5 } from "./nl/part-5.js";
import { nlPart6 } from "./nl/part-6.js";
import { nlPart7 } from "./nl/part-7.js";

/**
 * Dutch: one flat pack in parts (the area files carry the other languages). The locale test checks it
 * has every English key with the same placeholders; a key missing here would show in English.
 */
const dutch: Record<string, string> = { ...nlPart1, ...nlPart2, ...nlPart3, ...nlPart4, ...nlPart5, ...nlPart6, ...nlPart7, ...nlLate, ...nlLate2 };
/** English keys the Dutch pack does not translate yet (the locale test requires none). */
export function dutchMissing(): string[] { return Object.keys(en).filter((key) => typeof dutch[key] !== "string"); }
export const nl = Object.fromEntries(Object.keys(en).map((key) => [key, dutch[key] ?? (en as Record<string, string>)[key]!])) as Messages;
