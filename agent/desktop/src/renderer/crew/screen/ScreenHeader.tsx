import { ChevronDown, Eye, Monitor, Square } from "lucide-react";
import type { CrewView } from "../slots/types.js";
import { useState } from "react";
import type { ComputerControlState } from "../../../main/crew/computer/api.js";
import { Button, Menu, StatusDot, useMenu, type MenuEntry } from "../../ui/index.js";
import { useT } from "../locales/use-locale.js";
import { openProfileTab } from "../slots/profile-tabs.js";
import { useCrewFeatureEvent } from "../view.js";
import { desktopApi } from "./SandboxPanel.js";
import { placeOf } from "./ScreenTab.js";
import { COMPUTER, computerApi, screenOverlay, useComputer } from "./state.js";

/**
 * In the window header, as plain muted status text: a bot of this chat using the screen (with Watch
 * and the stop switch), the person holding the screen, or a bot waiting for it. Otherwise, for a bot
 * with a computer, a quiet "Bot's screen" button to its Screen tab.
 */
export function ScreenHeader({ view }: { view: CrewView }) {
  const t = useT();
  const { overview } = useComputer();
  const menu = useMenu();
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
  // Holding the screen shows in the dock above the message box; the header says nothing more.
  const status = busy ? { words: t("browser.screen.header.usingMac", { name: busy.botName }), watch: () => screenOverlay.open({ kind: "watch" }), stop: true }
    : waiting && !control.taken ? { words: t("browser.screen.header.waiting"), watch: null, stop: true }
    : !control.taken && own ? { words: t("browser.screen.header.ownDesktop", { name: own.botName }), watch: () => void desktopApi.openViewer(desktop!.botId, true).catch(report), stop: false }
    : null;
  const bot = view.bot;
  if (!status) {
    if (!bot || view.channel || placeOf(bot) === "off" || control.taken) return null;
    const working = view.activity({ kind: "bot", id: bot.id }).working;
    return <Button variant="ghost" size="sm" className="screen-header-toggle" icon={<Monitor size={13} />} title={t("screen.botScreen.title", { name: bot.name })} onClick={() => openProfileTab("screen")}>
      {t("screen.botScreen")}{working && <StatusDot status="working"><span className="sr-only">{t("screen.botScreen.live")}</span></StatusDot>}
    </Button>;
  }
  // One quiet control: the status words, and a menu with Watch, the Screen tab and Stop.
  const entries: MenuEntry[] = [
    ...(status.watch ? [{ id: "watch", label: t("screen.watch"), icon: <Eye size={14} />, run: status.watch }] : []),
    ...(bot && !view.channel ? [{ id: "tab", label: t("screen.botScreen"), icon: <Monitor size={14} />, run: () => openProfileTab("screen") }] : []),
    ...(status.stop ? [{ kind: "separator" as const, id: "s" }, { id: "stop", label: t("browser.screen.header.stop"), icon: <Square size={14} />, danger: true, run: () => void computerApi.stopAll() }] : []),
  ];
  return <>
    <button type="button" className="screen-header" aria-haspopup="menu" aria-expanded={menu.anchor !== null} aria-label={`${t("browser.screen.settings.computerUse")}: ${status.words}`}
      onClick={(event) => menu.toggle(event.currentTarget)}>
      <StatusDot status={busy || own ? "working" : "waiting"} className="min-w-0"><span className="truncate" role="status">{status.words}</span></StatusDot>
      <ChevronDown size={13} aria-hidden="true" className="flex-none text-muted" />
    </button>
    {menu.anchor && <Menu label={t("browser.screen.settings.computerUse")} anchor={menu.anchor} close={menu.close} align="end" entries={entries} />}
  </>;
}
