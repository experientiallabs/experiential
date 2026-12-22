import type { SkillDraft } from "../../shared.js";
import type { BundleMemory } from "./types.js";
import type { AutomationDraft } from "../crew/automations/types.js";

/**
 * How an import reaches the Crew features that own skills, memory and automations, and how an export
 * reads them back. Each feature provides its part when it is ready (`provideCrewSetup`); the import
 * and export call through here, so every write goes through the owning feature's own store (its
 * per-owner queue, journal and checks). A missing part means that feature is not running.
 */
export interface CrewSetupParts {
  skills: {
    /** Adds a skill switched off and unreviewed, to a bot's own skills or the shared library. Returns the name it got. */
    addOff(draft: SkillDraft, options: { botId?: string; replace: boolean; source: string }): Promise<string>;
    /** The library's skills and each bot's own (both on and off), for an export. */
    all(): Promise<{ botId?: string; draft: SkillDraft }[]>;
  };
  memory: {
    write(botId: string, memory: BundleMemory, replace: boolean): Promise<void>;
    read(botId: string): Promise<BundleMemory | null>;
    appendAbout(text: string): Promise<void>;
    readAbout(): Promise<string>;
  };
  automations: {
    /** Creates an automation paused; `replace` overwrites the one with that name. */
    addPaused(draft: AutomationDraft, options: { replace: boolean }): Promise<void>;
    list(): { name: string; botId: string | null; instructions: string; schedule?: AutomationDraft["schedule"]; timeZone?: string }[];
  };
}

const parts: Partial<CrewSetupParts> = {};

export function provideCrewSetup<K extends keyof CrewSetupParts>(key: K, part: CrewSetupParts[K]): void { parts[key] = part; }

export function crewSetupPart<K extends keyof CrewSetupParts>(key: K): CrewSetupParts[K] {
  const part = parts[key];
  if (!part) throw new Error("Crew is still starting. Try again in a moment.");
  return part;
}
