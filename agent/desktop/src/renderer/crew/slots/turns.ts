import { defineSlot } from "./registry.js";
import type { TimelineSource, TurnDecoration } from "./types.js";

/** Marks around the transcript's turns. A feature calls `turnDecorations.register(...)` from its own file. */
export const turnDecorations = defineSlot<TurnDecoration>("turn decoration");
/** Rows of the transcript that belong to no turn, merged with the turns by time. */
export const timelineSources = defineSlot<TimelineSource>("timeline source");
