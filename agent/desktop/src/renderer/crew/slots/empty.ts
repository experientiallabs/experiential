import { defineSlot } from "./registry.js";
import type { EmptyState } from "./types.js";

/** What an empty chat shows, per bot or channel: lines under the chat's own, or one in its place. */
export const emptyStates = defineSlot<EmptyState>("empty state");
