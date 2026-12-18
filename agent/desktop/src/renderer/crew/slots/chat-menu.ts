import { defineSlot } from "./registry.js";
import type { ChatMenuItem } from "./types.js";

/** Crew's chat menu items. A feature calls `chatMenuItems.register(...)` from its own file. */
export const chatMenuItems = defineSlot<ChatMenuItem>("chat menu item");
