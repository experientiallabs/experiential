import { defineSlot } from "./registry.js";
import type { SlashCommandSource } from "./types.js";

/** "/" commands features add to the message box, between the built-in commands and the skills. */
export const slashCommands = defineSlot<SlashCommandSource>("slash command");
