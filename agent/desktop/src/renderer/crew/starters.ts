import type { CrewBotDraft } from "../../shared.js";
import { builtinTemplates } from "../../main/crew/templates.js";
import { t } from "./locales/use-locale.js";

/** The crew a new roster can start from: the bundled "Launch team" template, so the two never drift. */
const launch = builtinTemplates.find((template) => template.id === "launch-team")!.file;

/** Bots a new roster can start from: the template's, with role and personality in the window's language when used. */
export const starterBots: Omit<CrewBotDraft, "model">[] = launch.bots.map(({ name, color }) => {
  const key = name.toLowerCase();
  return { name, color, get role() { return t(`crew.starter.${key}.role`); }, get personality() { return t(`crew.starter.${key}.personality`); } };
});

export const starterChannel = { get name() { return t("crew.starter.channel"); }, lead: launch.channels[0]!.lead, instructions: launch.channels[0]!.instructions } as const;
