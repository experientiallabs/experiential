import { Eye, Monitor, Square } from "lucide-react";
import type { CrewView } from "../slots/types.js";
import { useState } from "react";
import type { ComputerControlState } from "../../../main/crew/computer/api.js";
import { useT } from "../locales/use-locale.js";
import { openProfileTab } from "../slots/profile-tabs.js";
import { useCrewFeatureEvent } from "../view.js";
import { desktopApi } from "./SandboxPanel.js";
import { placeOf } from "./ScreenTab.js";
import { COMPUTER, computerApi, screenOverlay, useComputer } from "./state.js";

/**
 * In the window header while a bot of this chat uses the screen: who and what, Watch, and the stop
 * switch. Otherwise, for a bot with a computer, a "Bot's screen" button to its Screen tab, with a
 * live dot while the bot works.
 */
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
  const report = (error: Error) => view.report(error.message);
  if (!busy && !waiting && own) return <span className="screen-header" role="status" aria-label={t("browser.screen.settings.computerUse")}>
    <span className="screen-header-dot" aria-hidden />
    <span className="truncate">{t("browser.screen.header.ownDesktop", { name: own.botName })}</span>
    <button type="button" className="screen-header-watch" title={t("screen.watch.title")}
      onClick={() => void desktopApi.openViewer(desktop!.botId, true).catch(report)}><Eye size={12} aria-hidden />{t("screen.watch")}</button>
  </span>;
  if (!busy && !waiting) {
    const bot = view.bot;
    if (!bot || view.channel || placeOf(bot) === "off") return null;
    const working = view.activity({ kind: "bot", id: bot.id }).working;
    return <button type="button" className="screen-header-toggle" title={t("screen.botScreen.title", { name: bot.name })} onClick={() => openProfileTab("screen")}>
      <Monitor size={13} aria-hidden />{t("screen.botScreen")}{working && <span className="screen-header-dot" aria-label={t("screen.botScreen.live")} />}
    </button>;
  }
  return <span className="screen-header" role="status" aria-label={t("browser.screen.settings.computerUse")}>
    <span className="screen-header-dot" aria-hidden />
    <span className="truncate">{busy ? t("browser.screen.header.usingMac", { name: busy.botName }) : control.taken ? t("browser.screen.header.waitingYou") : t("browser.screen.header.waiting")}</span>
    {busy && <button type="button" className="screen-header-watch" title={t("screen.watch.title")} onClick={() => screenOverlay.open({ kind: "watch" })}><Eye size={12} aria-hidden />{t("screen.watch")}</button>}
    <button type="button" className="icon-button" aria-label={t("browser.screen.header.stop")} title={t("browser.screen.header.stop")} onClick={() => void computerApi.stopAll()}><Square size={12} /></button>
  </span>;
}
