import { defineSlot } from "./registry.js";
import type { ComposerAccessory, ComposerAddon, ComposerBanner, ComposerChipSource, ComposerGoal, ComposerMenuItem } from "./types.js";

/** Crew's composer accessorys. A feature calls `composerAccessories.register(...)` from its own file. */
export const composerAccessories = defineSlot<ComposerAccessory>("composer accessory");
/** Crew's composer addons: mention menus, send modes and placeholders. */
export const composerAddons = defineSlot<ComposerAddon>("composer addon");
/** Strips above the message box (a call in progress, attached pictures). */
export const composerBanners = defineSlot<ComposerBanner>("composer banner");
/**
 * Who runs "Work until done" and `/goal` for a chat. The first entry that applies starts the goal;
 * with none, the message box sends the goal as a message that asks the bot to keep going.
 */
export const composerGoals = defineSlot<ComposerGoal>("composer goal");
/** Chips beside the model chip: things that go with the next message (a comment on a file). */
export const composerChips = defineSlot<ComposerChipSource>("composer chip");
/** Rows of the message box's "+" menu, after attach and goal. */
export const composerMenuItems = defineSlot<ComposerMenuItem>("composer menu item");
