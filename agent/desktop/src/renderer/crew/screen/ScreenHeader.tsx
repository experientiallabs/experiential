import { Square } from "lucide-react";
import type { CrewView } from "../slots/types.js";
import { useState } from "react";
import type { ComputerControlState } from "../../../main/crew/computer/api.js";
import { useT } from "../locales/use-locale.js";
import { useCrewFeatureEvent } from "../view.js";
import { COMPUTER, computerApi, useComputer } from "./state.js";

/** In the window header while a bot of this chat uses the screen: who and what, and the stop switch. */
export function ScreenHeader({ view }: { view: CrewView }) {
  const t = useT();
  const { overview } = useComputer();
  const [desktop, setDesktop] = useState<{ botId: string; state: ComputerControlState } | null>(null);
  useCrewFeatureEvent(COMPUTER, "desktop", (payload) => setDesktop(payload as { botId: string; state: ComputerControlState }));
  const control = overview?.control;
  const conversationId = view.conversationId;
  if (!control || !conversationId) return null;
  const busy = control.busy?.conversationId === conversationId ? control.busy : null;
  const waiting = control.waiting.some((entry) => entry.conversationId === conversationId);
  // A bot working in its private desktop.
  const own = desktop && desktop.botId === view.bot?.id && (desktop.state.busy?.conversationId === conversationId) ? desktop.state.busy : null;
  if (!busy && !waiting && own) return <span className="screen-header" role="status" aria-label={t("browser.screen.settings.computerUse")}>
    <span className="screen-header-dot" aria-hidden />
    <span className="truncate">{t("browser.screen.header.ownDesktop", { name: own.botName })}</span>
  </span>;
  if (!busy && !waiting) return null;
  return <span className="screen-header" role="status" aria-label={t("browser.screen.settings.computerUse")}>
    <span className="screen-header-dot" aria-hidden />
    <span className="truncate">{busy ? t("browser.screen.header.usingMac", { name: busy.botName }) : control.taken ? t("browser.screen.header.waitingYou") : t("browser.screen.header.waiting")}</span>
    <button type="button" className="icon-button" aria-label={t("browser.screen.header.stop")} title={t("browser.screen.header.stop")} onClick={() => void computerApi.stopAll()}><Square size={12} /></button>
  </span>;
}
