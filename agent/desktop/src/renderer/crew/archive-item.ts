import type { CrewRoster } from "../../shared.js";
import { archiveRefusal } from "../../crew-archive.js";
import { t } from "./locales/use-locale.js";

/** The Archive menu item's state for a bot: unavailable, with the reason on its own line, when the host would refuse it. */
export function archiveItemState(roster: Pick<CrewRoster, "bots" | "channels">, botId: string): { disabled?: true; hint?: string } {
  const refusal = archiveRefusal(roster, botId);
  if (!refusal) return {};
  return { disabled: true, hint: refusal.kind === "last" ? t("roster.archive.last") : t("roster.archive.leads", { channels: refusal.channels.join(", ") }) };
}
