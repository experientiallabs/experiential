import { defineSlot } from "./registry.js";
import type { PromptRenderer } from "./types.js";

/** How a turn's user message is drawn. Entries wrap the usual bubble in order. */
export const promptRenderers = defineSlot<PromptRenderer>("prompt renderer");
