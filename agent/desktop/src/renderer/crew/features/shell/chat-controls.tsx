import { useState } from "react";
import type { CrewBot, CrewChannel, CrewChat } from "../../../../shared.js";
import type { HoldReason } from "../../../../main/crew-features/shell/core.js";
import type { NotifyRule } from "../../../../main/crew-features/shell/index.js";
import { openSettings } from "../../../components/SettingsDialog.js";
import { useT } from "../../locales/use-locale.js";
import type { CrewView } from "../../slots/types.js";
import { Button, Credits } from "../../../ui/index.js";
import { problemOf, shell, useShellStatus } from "./api.js";
import { CapBar, CapEditor, Select } from "./controls.js";
import { capWords } from "./settings-spending.js";

const holdKey: Record<HoldReason, string> = { "all-paused": "hold.allPaused", paused: "hold.paused", cap: "hold.cap", "app-cap": "hold.appCap", "channel-cap": "hold.channelCap" };

/** The bot's Usage tab: credits used, its cap, when it notifies, and pausing. */
export function BotUsageTab({ bot }: { bot: CrewBot }) {
  const t = useT();
  const { status } = useShellStatus();
  const [problem, setProblem] = useState("");
  const entry = status?.bots[bot.id];
  if (!status || !entry) return null;
  const rules: Array<{ value: NotifyRule; label: string }> = [{ value: "all", label: t("notify.all") }, { value: "needs-you", label: t("notify.needsYou") }, { value: "off", label: t("notify.off") }];
  return <div className="crew-shell-tab">
    <dl className="crew-shell-stats" title={t("spend.inCredits")}>
      <div><dt>{t("spend.today")}</dt><dd><Credits credits={entry.spend.today} /></dd></div>
      <div><dt>{t("spend.month")}</dt><dd><Credits credits={entry.spend.month} /></dd></div>
      <div><dt>{t("spend.total")}</dt><dd><Credits credits={entry.spend.total} /></dd></div>
      <div><dt>{t("roster.usage.turnsMonth")}</dt><dd>{entry.spend.turns.toLocaleString()}</dd></div>
      <div><dt>{t("roster.usage.tokensMonth")}</dt><dd>{entry.spend.tokens.toLocaleString()}</dd></div>
    </dl>
    <button type="button" className="crew-settings-link self-start" onClick={() => openSettings("crew-spending")}>{t("roster.usage.allBots")}</button>
    <section aria-label={t("spend.capOf", { name: bot.name })}>
      <h3>{t("tab.cap")}</h3>
      {entry.cap && <div className="crew-shell-capline"><CapBar ratio={entry.cap.ratio} label={t("spend.capOf", { name: bot.name })} />
        <span>{capWords(t, entry.cap, status.settings.capStops)}</span></div>}
      <CapEditor label={t("spend.capOf", { name: bot.name })} cap={entry.cap?.cap ?? null} save={(cap) => shell.setCap(bot.id, cap)} />
    </section>
    <section aria-label={t("tab.notifications")}>
      <h3>{t("tab.notifications")}</h3>
      <Select label={t("notifications.ruleFor", { name: bot.name })} value={entry.notify} options={rules} onChange={(rule) => void shell.setNotify({ kind: "bot", id: bot.id }, rule).catch((error) => setProblem(problemOf(error)))} />
    </section>
    {/* A bot's tool approval is edited in one place: its settings panel and the chip under the message box. */}
    <section aria-label={t("tab.pause")}>
      <h3>{t("tab.pause")}</h3>
      <p className="crew-shell-hint">{entry.hold ? t(holdKey[entry.hold], { name: bot.name }) : t("tab.pauseHint")}</p>
      <Button size="sm" onClick={() => void shell.setPaused(bot.id, !entry.paused).catch((error) => setProblem(problemOf(error)))}>{entry.paused ? t("pause.resume", { name: bot.name }) : t("pause.pause", { name: bot.name })}</Button>
    </section>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
  </div>;
}

export function ChannelAlertsTab({ channel }: { channel: CrewChannel }) {
  const t = useT();
  const { status } = useShellStatus();
  const [problem, setProblem] = useState("");
  if (!status) return null;
  const rules: Array<{ value: NotifyRule; label: string }> = [{ value: "all", label: t("notify.all") }, { value: "needs-you", label: t("notify.needsYou") }, { value: "off", label: t("notify.off") }];
  const cap = status.channels[channel.id]?.cap ?? null;
  return <div className="crew-shell-tab">
    <section aria-label={t("spend.capOf", { name: channel.name })}>
      <h3>{t("tab.cap")}</h3>
      <p className="crew-shell-hint">{t("channelCap.hint")}</p>
      {cap && <div className="crew-shell-capline"><CapBar ratio={cap.ratio} label={t("spend.capOf", { name: channel.name })} />
        <span>{capWords(t, cap, status.settings.capStops)}</span></div>}
      <CapEditor label={t("spend.capOf", { name: channel.name })} cap={cap?.cap ?? null} save={(next) => shell.setChannelCap(channel.id, next)} />
    </section>
    <section aria-label={t("tab.notifications")}>
      <h3>{t("tab.notifications")}</h3>
      <Select label={t("notifications.ruleFor", { name: channel.name })} value={status.channels[channel.id]?.notify ?? "all"} options={rules} onChange={(rule) => void shell.setNotify({ kind: "channel", id: channel.id }, rule).catch((error) => setProblem(problemOf(error)))} />
    </section>
    {problem && <p role="alert" className="connector-problem">{problem}</p>}
  </div>;
}

/**
 * Under the message box of a paused or capped bot: why its messages wait, how many wait, and the way
 * out (resume, raise the cap).
 */
export function HeldRow({ chat, view }: { chat: CrewChat; view: CrewView }) {
  const t = useT();
  const { status } = useShellStatus();
  if (!status) return null;
  const key = `${chat.kind}:${chat.id}`;
  const held = status.held.filter((entry) => `${entry.chat.kind}:${entry.chat.id}` === key);
  const botId = chat.kind === "bot" ? chat.id : view.roster.channels.find((channel) => channel.id === chat.id)?.leadId;
  const bot = view.roster.bots.find((entry) => entry.id === botId);
  const reason = (botId ? status.bots[botId]?.hold : null) ?? (chat.kind === "channel" ? status.channels[chat.id]?.hold : null) ?? null;
  if (!reason && !held.length) return null;
  const name = bot?.name ?? "";
  const action = reason === "paused" ? { label: t("pause.resume", { name }), run: () => shell.setPaused(botId!, false) }
    : reason === "all-paused" ? { label: t("tray.resumeAll"), run: () => shell.setPausedAll(false) }
    : reason ? { label: t("hold.raiseCap"), run: async () => openSettings("crew-spending") } : null;
  return <span className="crew-shell-held" role="status" aria-label={t("hold.label")}>
    <span className="crew-shell-held-dot" aria-hidden />
    <span className="truncate">{reason ? t(holdKey[reason], { name }) : t("hold.sending")}{held.length > 0 && ` · ${t("hold.waiting", { count: held.length })}`}</span>
    {action && <button type="button" className="crew-shell-held-action" onClick={() => void action.run().catch((error) => view.report(problemOf(error)))}>{action.label}</button>}
    {held.length > 0 && <button type="button" className="crew-shell-held-action" title={held.map((entry) => entry.prompt).join("\n\n").slice(0, 600)} onClick={() => void Promise.all(held.map((entry) => shell.discardHeld(entry.id))).catch(() => {})}>{t("hold.discard")}</button>}
  </span>;
}
