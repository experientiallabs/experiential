import { defineSlot } from "./registry.js";
import type { SettingsSectionEntry } from "./types.js";

/** Crew's settings sections. A feature calls `settingsSections.register(...)` from its own file. */
export const settingsSections = defineSlot<SettingsSectionEntry>("settings section");
