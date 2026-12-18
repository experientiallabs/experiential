import type { CrewBot } from "./crew-types.js";
import { defaultBotSettings } from "./main/crew-roster.js";

/** The roster fields a test's bot gets when the test does not care about them (not paused, no threads, default settings). */
export function botFields(): Pick<CrewBot, "paused" | "archivedAt" | "threads" | "folders" | "threadMeta" | "settings"> {
  return { paused: false, archivedAt: null, threads: [], folders: [], threadMeta: {}, settings: defaultBotSettings() };
}
