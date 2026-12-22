import type { chatSlotsEn } from "./chat-slots.js";
import { chatSlotsPacks1 } from "./chat-slots-packs-1.js";
import { chatSlotsPacks2 } from "./chat-slots-packs-2.js";
import { chatSlotsPacks3 } from "./chat-slots-packs-3.js";

/** One language's text for every key of `chatSlotsEn`. */
export type ChatSlotsPack = Record<keyof typeof chatSlotsEn, string>;
/** The chat slots' text in each translated language; every pack spreads its own. */
export const chatSlotsPacks = { ...chatSlotsPacks1, ...chatSlotsPacks2, ...chatSlotsPacks3 };
