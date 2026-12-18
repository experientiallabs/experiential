import { defineSlot } from "./registry.js";
import type { ComposerAccessory, ComposerAddon, ComposerBanner } from "./types.js";

/** Crew's composer accessorys. A feature calls `composerAccessories.register(...)` from its own file. */
export const composerAccessories = defineSlot<ComposerAccessory>("composer accessory");
/** Crew's composer addons: mention menus, send modes and placeholders. */
export const composerAddons = defineSlot<ComposerAddon>("composer addon");
/** Strips above the message box (a call in progress, attached pictures). */
export const composerBanners = defineSlot<ComposerBanner>("composer banner");
