import { defineSlot } from "./registry.js";
import type { MainView } from "./types.js";

/** Views that replace the open chat's transcript and message box. A feature calls `mainViews.register(...)`. */
export const mainViews = defineSlot<MainView>("main view");
