import type { CrewBotDraft } from "../../shared.js";
import { builtinTemplates } from "../../main/crew/templates.js";

/** The crew a new roster can start from: the bundled "Launch team" template, so the two never drift. */
const launch = builtinTemplates.find((template) => template.id === "launch-team")!.file;

/** Bots a new roster can start from. The model is filled in from the account's catalog. */
export const starterBots: Omit<CrewBotDraft, "model">[] = launch.bots.map(({ name, role, color, personality }) => ({ name, role, color, personality }));

export const starterChannel = { name: launch.channels[0]!.name, lead: launch.channels[0]!.lead, instructions: launch.channels[0]!.instructions } as const;
