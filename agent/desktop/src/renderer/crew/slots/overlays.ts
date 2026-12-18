import { defineSlot } from "./registry.js";
import type { Overlay } from "./types.js";

/** Crew's overlays. A feature calls `overlays.register(...)` from its own file. */
export const overlays = defineSlot<Overlay>("overlay");
