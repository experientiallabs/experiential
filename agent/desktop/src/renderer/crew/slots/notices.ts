import { defineSlot } from "./registry.js";
import type { Overlay } from "./types.js";

/**
 * Crew's window notices: strips drawn in flow under the chat header (low disk, a failed install), so
 * they push the transcript down instead of covering it. A feature calls `windowNotices.register(...)`.
 */
export const windowNotices = defineSlot<Overlay>("window notice");
