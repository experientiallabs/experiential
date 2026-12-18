import { defineSlot } from "./registry.js";
import type { MessageFooter, MessageRenderer } from "./types.js";

export type ToolRenderer = Extract<MessageRenderer, { tool: string }>;
export type EventRenderer = Extract<MessageRenderer, { event: string }>;

/** Crew's message renderers. A feature calls `messageRenderers.register(...)` from its own file. */
export const messageRenderers = defineSlot<MessageRenderer>("message renderer");
/** Typed helpers, so `render`'s props are inferred: `messageRenderers.register(toolRenderer({ ... }))`. */
export const toolRenderer = (entry: ToolRenderer): MessageRenderer => entry;
export const eventRenderer = (entry: EventRenderer): MessageRenderer => entry;
/** Controls under a bot's reply, after its text (read aloud, a call's record). */
export const messageFooters = defineSlot<MessageFooter>("message footer");
