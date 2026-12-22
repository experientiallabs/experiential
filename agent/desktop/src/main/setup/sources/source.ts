import type { Machine } from "../../crew/ai-apps.js";
import type { DetectedSource, SetupBundle } from "../types.js";

export type { Machine };

/**
 * One place a setup can come from on this computer. `detect` is cheap (names and counts) and `read`
 * returns everything for the review; both only read, never follow a link out of the home folder,
 * never open a credential, session, history or `.env` file, and never return a secret value (env and
 * header values are blank, text is scrubbed). A source that is not on this computer answers null.
 */
export interface SetupSourceReader {
  id: string;
  detect(machine: Machine): Promise<DetectedSource | null>;
  read(machine: Machine): Promise<SetupBundle | null>;
}

/** The counts a detected source shows, from its bundle. */
export function countsOf(bundle: SetupBundle): DetectedSource["counts"] {
  return {
    bots: bundle.bots.length, skills: bundle.skills.length, connectors: bundle.connectors.length,
    instructions: bundle.instructions.length + (bundle.person ? 1 : 0),
    memory: bundle.bots.filter((bot) => bot.memory).length, automations: bundle.automations.length,
  };
}

/** A detected source from a full read: the simple way for sources whose read is small. */
export async function detectByReading(reader: Pick<SetupSourceReader, "id" | "read">, machine: Machine): Promise<DetectedSource | null> {
  const bundle = await reader.read(machine);
  if (!bundle) return null;
  const counts = countsOf(bundle);
  if (!Object.values(counts).some((count) => count > 0)) return null;
  return { id: reader.id, source: bundle.source, counts, botNames: bundle.bots.map((bot) => bot.name) };
}
