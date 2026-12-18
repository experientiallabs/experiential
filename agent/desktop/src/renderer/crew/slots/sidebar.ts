import { defineSlot } from "./registry.js";
import type { SidebarSection } from "./types.js";

/** Crew's sidebar sections. A feature calls `sidebarSections.register(...)` from its own file. */
export const sidebarSections = defineSlot<SidebarSection>("sidebar section");
