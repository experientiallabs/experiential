import { defineSlot } from "./registry.js";
import type { PaletteCommand } from "./types.js";

/** Commands a feature adds to the command palette (⌘K / Ctrl+K), after the app's own commands. */
export const paletteCommands = defineSlot<PaletteCommand>("palette command");
