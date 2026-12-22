import type { HealthApi } from "../../../../main/crew-features/health.js";
import type { Decision } from "../../../../main/crew/decisions.js";
import type { CrewRoster } from "../../../../shared.js";
import { t } from "../../locales/use-locale.js";
import { crewFeature } from "../../view.js";

export const HEALTH = "health";
export const health = crewFeature<HealthApi>(HEALTH);

/** A bot's or channel's name from the roster, or a short placeholder when it is gone. */
export function nameIn(roster: CrewRoster, kind: "bot" | "channel", id: string): string {
  const found = kind === "bot" ? roster.bots.find((bot) => bot.id === id) : roster.channels.find((channel) => channel.id === id);
  return found?.name ?? t("health.gone");
}

/** One decision as the window reads it ("Routed to Bo (0.82)"). */
export function decisionText(entry: Decision, roster: CrewRoster): string {
  const bot = entry.botId ? nameIn(roster, "bot", entry.botId) : "";
  const sure = entry.probability !== undefined ? entry.probability.toFixed(2) : "";
  switch (entry.kind) {
    case "route":
      if (entry.everyone) return t("health.decision.everyone", { probability: sure });
      if (entry.fallback) return t("health.decision.fallback", { name: bot });
      return t("health.decision.routed", { name: bot, probability: sure });
    case "pause": return bot ? t("health.decision.paused", { name: bot }) : t("health.decision.pausedAll");
    case "resume": return bot ? t("health.decision.resumed", { name: bot }) : t("health.decision.resumedAll");
    case "cap": return bot ? t("health.decision.cap", { name: bot }) : t("health.decision.capApp");
    case "approval": return entry.outcome === "deny" ? t("health.decision.denied") : t("health.decision.allowed");
  }
}

/** Bytes as the window shows sizes. */
export function sizeText(bytes: number): string {
  if (bytes < 1024) return t("health.bytes", { count: String(bytes) });
  if (bytes < 1024 * 1024) return t("health.kb", { count: (bytes / 1024).toFixed(0) });
  return t("health.mb", { count: (bytes / 1048576).toFixed(1) });
}
