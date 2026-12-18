import type { CrewBotDraft } from "../../shared.js";
import { t } from "./locales/use-locale.js";

/** A starter bot: the name stays as is; role and personality read the window's language when used. */
function starter(name: string, color: CrewBotDraft["color"], key: string): Omit<CrewBotDraft, "model"> {
  return {
    name, color,
    get role() { return t(`crew.starter.${key}.role`); },
    get personality() { return t(`crew.starter.${key}.personality`); },
  };
}

/** Bots a new roster can start from. The model is filled in from the account's catalog. */
export const starterBots: Omit<CrewBotDraft, "model">[] = [
  starter("Nova", "green", "nova"),
  starter("Orin", "blue", "orin"),
  starter("Wren", "violet", "wren"),
];

export const starterChannel = { get name() { return t("crew.starter.channel"); }, lead: "Nova" } as const;
