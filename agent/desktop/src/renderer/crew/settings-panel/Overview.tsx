import { useEffect, useState } from "react";
import type { CrewBotChange, CrewPromptSection } from "../../../shared.js";
import { readAdvanced } from "../../components/SettingsDialog.js";
import { useCrewView } from "../view.js";
import { useSaver } from "./controls.js";
import { byteLength, formatCount, reachLines, relativeTime, tokenEstimate } from "./overview-lines.js";
import { useCrewShell } from "../shell.js";
import { useAutomations } from "../automations/store.js";
import { shell as shellApi, useShellStatus } from "../features/shell/api.js";
import { placeOf } from "../screen/ScreenTab.js";
import { Switch } from "../../ui/index.js";
import { t, useT } from "../locales/use-locale.js";

/** Reads a host value for a bot, again whenever `key` changes; `undefined` while loading, `null` on failure. */
function useHost<T>(read: () => Promise<T>, key: unknown): T | null | undefined {
  const [value, setValue] = useState<T | null | undefined>(undefined);
  useEffect(() => {
    let live = true;
    read().then((next) => { if (live) setValue(next); }, () => { if (live) setValue(null); });
    return () => { live = false; };
  }, [key]); // `read` is a fresh closure each render; `key` decides when to read again.
  return value;
}

/**
 * The head of a bot's settings (N6): its standing instructions in one line with Read all; Setup ideas
 * for what is still missing (each opens its section) and Set up with the bot; what it Does, Can reach
 * and Won't; and its recent changes, any of which Undo can take back when it allows.
 */
export function BotOverview({ open, close }: { open(section: string): void; close(): void }) {
  const t = useT();
  const { bot } = useSaver();
  const view = useCrewView();
  const shell = useCrewShell();
  const { state } = view;
  const connectors = useHost(() => window.desktop.connectors(), bot.conversationId);
  const { snapshot } = useAutomations();
  const selections = state.conversations.find((conversation) => conversation.id === bot.conversationId)?.connectors ?? [];
  const apps = [...new Set(selections.map((selection) => connectors?.find((entry) => entry.id === selection.id)?.name ?? selection.id))];
  const connectedElsewhere = (connectors ?? []).filter((entry) => entry.configured && (entry.accounts ?? []).some((account) => !account.signedOut)).map((entry) => entry.name);
  const automations = (snapshot?.automations ?? []).filter((entry) => entry.chat.kind === "bot" && entry.chat.id === bot.id);
  // Skills it learned (its own chat skills) count as what it does, beside its automations.
  const learned = (useHost(() => window.desktop.skills(bot.conversationId), bot.conversationId) ?? []).filter((skill) => skill.scope === "chat");
  const does = [...automations.map((entry) => entry.name), ...learned.map((skill) => skill.name)];
  const webhooks = automations.filter((entry) => !!entry.webhook).length;
  const { status } = useShellStatus();
  const notify = status?.bots[bot.id]?.notify ?? "all";
  const place = placeOf(bot);
  const head = bot.personality.trim().split("\n")[0]!.trim();
  const reach = reachLines(bot, apps, state.browserChats.includes(bot.conversationId));
  const wont = [
    // What it may use is its own access: apps connected in the app but not given to it are named as such, never as "no apps".
    ...apps.length ? [] : connectedElsewhere.length ? [t("shellui.overview.appsNotGiven", { apps: connectedElsewhere.join(", ") })] : [t("shellui.overview.noApps")],
    ...bot.settings.approval.level === "ask" ? [t("shellui.overview.asksTool")] : bot.settings.approval.level === "edits" ? [t("shellui.overview.asksEdits")] : [],
    ...automations.some((entry) => entry.enabled) ? [] : [t("shellui.overview.cantStart")],
    ...bot.paused ? [t("shellui.overview.pausedNoWork")] : [],
  ];
  // Each idea opens the section that settles it; the role field takes focus at once.
  const ideas: { key: string; label: string; section: string; field?: string }[] = [
    ...bot.role.trim() ? [] : [{ key: "role", label: t("shellui.overview.stepRole"), section: "identity", field: "role" }],
    ...bot.personality.trim() ? [] : [{ key: "instructions", label: t("shellui.overview.stepInstructions"), section: "instructions" }],
    ...bot.settings.folder.kind === "private" ? [{ key: "folder", label: t("shellui.overview.stepFolder"), section: "folder" }] : [],
    ...apps.length ? [] : [{ key: "apps", label: t("shellui.overview.stepApps"), section: "apps" }],
  ];
  function go(idea: (typeof ideas)[number]) {
    open(idea.section);
    if (idea.field) setTimeout(() => document.querySelector<HTMLInputElement>(`aside.crew-settings [data-field="${idea.field}"]`)?.focus(), 60);
  }
  // Set up with the bot: the bot asks a few questions in its own chat (only when it is free).
  const busy = view.activity({ kind: "bot", id: bot.id }).working;
  function setUp() {
    close();
    view.select({ kind: "bot", id: bot.id });
    void shell.run(() => window.desktop.crew.send({ kind: "bot", id: bot.id }, t("shellui.overview.setupMessage")));
  }
  return <div className="crew-overview">
    {head ? <p title={bot.personality.trim()}>{head} <button type="button" className="crew-settings-link" onClick={() => open("instructions")}>{t("shellui.overview.readAll")}</button></p>
      : <p className="crew-settings-muted">{t("crew.profile.noPersonality")} <button type="button" className="crew-settings-link" onClick={() => open("instructions")}>{t("shellui.overview.writeThem")}</button></p>}
    {ideas.length > 0 && <section className="crew-overview-ideas" aria-label={t("roster.overview.setupIdeas")}>
      <h3>{t("roster.overview.setupIdeas")}</h3>
      <ul>{ideas.map((idea) => <li key={idea.key}><button type="button" className="crew-settings-link" onClick={() => go(idea)}>{idea.label}</button></li>)}</ul>
      <p className="crew-settings-muted"><button type="button" className="crew-settings-link" disabled={busy} onClick={setUp}>{t("roster.overview.setupWith")}</button> {t("shellui.overview.setupHint")}</p>
    </section>}
    <dl className="crew-overview-lines">
      <dt>{t("roster.overview.does")}</dt>
      <dd aria-label={t("roster.overview.does")}>{does.length ? does.join(", ") : t("shellui.overview.doesEmpty")}</dd>
      <dt>{t("roster.overview.canReach")}</dt>
      <dd aria-label={t("roster.overview.canReach")}>{reach.length ? reach.join(" · ") : t("shellui.overview.reachEmpty")}</dd>
      <dt>{t("roster.overview.wont")}</dt>
      <dd aria-label={t("roster.overview.wont")}>{wont.length ? wont.join(" ") : t("shellui.overview.wontEmpty")}</dd>
      {/* Where it works on a computer (Screen), how it reaches other programs (Bot API, webhooks), whether it notifies you. */}
      <dt>{t("roster.overview.where")}</dt>
      <dd aria-label={t("roster.overview.where")}><button type="button" className="crew-settings-link" onClick={() => open("screen")}>{placeTitle(place)}</button></dd>
      <dt>{t("roster.overview.connect")}</dt>
      <dd aria-label={t("roster.overview.connect")}>
        <button type="button" className="crew-settings-link" onClick={() => open("botapi")}>{t("sharing.botapi.tab")}</button>
        {" · "}{t("roster.overview.webhooks", { count: webhooks })}
      </dd>
      <dt><label htmlFor={`${bot.id}-notify`}>{t("roster.overview.notify")}</label></dt>
      <dd><Switch id={`${bot.id}-notify`} checked={notify !== "off"} onChange={(event) => void shell.run(async () => {
        await shellApi.setNotify({ kind: "bot", id: bot.id }, event.target.checked ? "all" : "off");
      })} /></dd>
    </dl>
    <RecentChanges />
  </div>;
}

/** Where a bot works on a computer, in the Screen section's own words. */
function placeTitle(place: ReturnType<typeof placeOf>): string {
  return place === "auto" ? t("browser.screen.tab.auto") : t(`browser.screen.pin.${place}`);
}

/** Every recent change to the bot (instructions, profile, model, settings), three at first; Undo where the change allows it. */
function RecentChanges() {
  const t = useT();
  const { bot, save } = useSaver();
  const [all, setAll] = useState(false);
  const changes = useHost(() => window.desktop.crew.botHistory(bot.id), `${bot.model}|${bot.personality}|${bot.role}|${bot.name}|${JSON.stringify(bot.settings)}`);
  if (changes === undefined) return null;
  if (changes === null) return <p className="crew-settings-error">{t("shellui.overview.changesFailed")}</p>;
  const shown = all ? changes : changes.slice(0, 3);
  async function undo(change: CrewBotChange) {
    await save(change.field === "model" ? "model" : "instructions", async () => {
      const soul = change.field === "instructions" ? await window.desktop.crew.soul(bot.id) : null;
      await window.desktop.crew.undoChange(bot.id, change.id, soul?.revision ?? "");
    });
  }
  return <section className="crew-overview-changes" aria-label={t("roster.overview.recent")}>
    <h3>{t("roster.overview.recent")}</h3>
    {changes.length ? <ul>{shown.map((change) => {
      const time = relativeTime(change.at);
      return <li key={change.id}>
        <span className="min-w-0 flex-1 truncate" title={change.summary}>{change.summary}</span>
        <span className="crew-settings-muted">{time}</span>
        {change.undoable && <button type="button" className="crew-settings-link" aria-label={t("shellui.soul.undoFrom", { time })} onClick={() => void undo(change)}>{t("shellui.toast.undo")}</button>}
      </li>;
    })}</ul> : <p className="crew-settings-muted">{t("shellui.overview.noChanges")}</p>}
    {changes.length > 3 && <button type="button" className="crew-settings-link" onClick={() => setAll(!all)}>{all ? t("shellui.overview.showFewer") : t("shellui.overview.viewAll")}</button>}
  </section>;
}

/** What the bot's model is sent, section by section, with its size: technical detail, so Advanced mode only. */
export function PromptPreview() {
  const t = useT();
  const { bot } = useSaver();
  const [advanced] = useState(readAdvanced);
  const sections = useHost<CrewPromptSection[]>(() => advanced ? window.desktop.crew.promptPreview(bot.id) : Promise.resolve([]), bot);
  if (!advanced) return null;
  if (sections === undefined) return <p className="crew-settings-muted">{t("shellui.overview.previewLoading")}</p>;
  if (sections === null) return <p className="crew-settings-error">{t("shellui.overview.previewFailed")}</p>;
  const bytes = sections.reduce((total, section) => total + byteLength(section.text), 0);
  return <details className="crew-overview-preview">
    <summary>{t("shellui.overview.previewSummary", { bytes: formatCount(bytes), tokens: formatCount(tokenEstimate(bytes)) })}</summary>
    {sections.map((section, index) => <details key={`${index}-${section.label}`} className="crew-overview-prompt">
      <summary><span>{section.label}</span><span className="crew-settings-muted">{t("shellui.overview.bytes", { bytes: formatCount(byteLength(section.text)) })}</span></summary>
      <pre tabIndex={0}>{section.text}</pre>
    </details>)}
  </details>;
}
