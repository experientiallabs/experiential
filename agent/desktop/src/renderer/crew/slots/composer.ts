import { defineSlot } from "./registry.js";
import type { ComposerAccessory, ComposerBanner } from "./types.js";

/** Crew's composer accessorys. A feature calls `composerAccessories.register(...)` from its own file. */
export const composerAccessories = defineSlot<ComposerAccessory>("composer accessory");
/** Strips above the message box (a call in progress, attached pictures). */
export const composerBanners = defineSlot<ComposerBanner>("composer banner");
