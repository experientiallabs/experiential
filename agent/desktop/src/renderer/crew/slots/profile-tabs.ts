import { defineSlot } from "./registry.js";
import type { ProfileTab } from "./types.js";

/** Crew's profile tabs. A feature calls `profileTabs.register(...)` from its own file. */
export const profileTabs = defineSlot<ProfileTab>("profile tab");
