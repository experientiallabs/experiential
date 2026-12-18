import { defineSlot } from "./registry.js";
import type { HeaderAction } from "./types.js";

/** Crew's header actions. A feature calls `headerActions.register(...)` from its own file. */
export const headerActions = defineSlot<HeaderAction>("header action");
