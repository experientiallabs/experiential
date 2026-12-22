import { Fragment, useEffect, useState, type KeyboardEvent } from "react";
import { MoreHorizontal, Settings, X } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import { ChiefBadge, ChiefLabel } from "../ChiefBadge.js";
import { IconButton, Menu, ModelName, tabPanelId, Tabs, useMenu, type MenuEntry } from "../../ui/index.js";
import { tabId } from "../../ui/Tabs.js";
import { uniqueTabs } from "../TabRow.js";
import { profilePages, setLivePanelTabs } from "../slots/profile-tabs.js";
import type { ProfileTab, ProfileTabProps } from "../slots/types.js";
import { useCrewShell } from "../shell.js";
import { useCrewView } from "../view.js";
import { openWorkFor } from "../workspace/WorkView.js";
import { ActivityTab } from "./ActivityTab.js";
import { ThreadsTab } from "./ThreadsTab.js";
import { t, useT } from "../locales/use-locale.js";
import { archiveItemState } from "../archive-item.js";
import { AvatarPicker } from "../settings-panel/AvatarPicker.js";
import { RenameField } from "../sidebar/Rows.js";

export interface BotPanelProps {
  bot: CrewBot;
  /** The open tab: activity, threads, files, or a feature's panel tab. */
  tab: string; setTab(tab: string): void;
}

/** The tab each bot's panel was last left on, kept on this computer (a convenience: none means Activity). */
const tabKey = (botId: string) => `crew-panel-tab:${botId}`;
function lastTab(botId: string): string | null { try { return localStorage.getItem(tabKey(botId)); } catch { return null; } }
function keepTab(botId: string, tab: string): void { try { localStorage.setItem(tabKey(botId), tab); } catch { /* Not kept; the panel still works. */ } }

/** The panel's own tabs, labelled in the window's language. */
const builtIn = (): { id: string; label: string }[] => [
  { id: "activity", label: t("shellui.panel.tab.activity") },
  { id: "threads", label: t("shellui.panel.tab.threads") },
  { id: "files", label: t("shell2.library.tab") },
];

const sameLabel = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase();

/**
 * Settings pages that are panel tabs right now (Screen while the bot uses a computer). Each entry's
 * hook runs on every render, in registration order (the slot is filled once at start).
 */
function useLiveTabs(props: ProfileTabProps): ProfileTab[] {
  const pages = profilePages("bot", "settings");
  const live = pages.map((entry) => entry.usePanel?.(props) ?? false);
  return pages.filter((_, index) => live[index]);
}

/** The panel's "..." menu: the bot's actions, then its work views on the Workspace. */
export function botMenuEntries(bot: CrewBot, props: ProfileTabProps, shell: ReturnType<typeof useCrewShell>): MenuEntry[] {
  const crew = window.desktop.crew, chat = props.chat;
  const work = profilePages("bot", "work");
  return [
    { id: "thread", label: t("shellui.threads.new"), run: () => void shell.newThread(bot.id) },
    { id: "pause", label: bot.paused ? t("shellui.manage.resume") : t("shellui.settings.row.pause"), run: () => void shell.run(() => crew.setFlags(chat, { paused: !bot.paused })) },
    { id: "hide", label: bot.hidden ? t("crew.sidebar.show") : t("crew.sidebar.hide"), run: () => void shell.run(() => crew.setFlags(chat, { hidden: !bot.hidden })) },
    { id: "duplicate", label: t("crew.sidebar.duplicate"), run: () => void shell.run(async () => { const copy = await crew.duplicateBot(bot.id); props.view.select({ kind: "bot", id: copy.id }); }) },
    { id: "archive", label: t("shellui.settings.row.archive"), ...archiveItemState(props.view.roster, bot.id), run: () => void shell.run(() => crew.archiveBot(bot.id, true)) },
    ...work.length ? [{ kind: "separator" as const, id: "work-separator" }, { kind: "heading" as const, id: "work-heading", label: t("shellui.work.heading") },
      ...work.map((entry): MenuEntry => ({ id: `work-${entry.id}`, label: entry.label, run: () => openWorkFor(entry, props) }))] : [],
    { kind: "separator", id: "delete-separator" },
    { id: "delete", label: t("shellui.menu.delete"), danger: true, run: () => shell.removeBot(bot) },
  ];
}

/**
 * The right-hand panel for an open bot, about what it is doing: who it is, then Activity, Threads,
 * Files and live views (Screen). Its configuration is behind the gear; its work views in the menu.
 */
export function BotPanel(props: BotPanelProps) {
  const t = useT();
  const { bot, tab, setTab } = props;
  const shell = useCrewShell();
  const view = useCrewView();
  const menu = useMenu();
  const [editing, setEditing] = useState<"name" | "role" | null>(null);
  useEffect(() => { setEditing(null); }, [bot.id]);
  const chat = { kind: "bot" as const, id: bot.id };
  const pageProps: ProfileTabProps = { chat, bot, view };
  const live = useLiveTabs(pageProps);
  const own = builtIn();
  // A feature's panel tab named like one of the panel's own ("Files") is drawn inside it.
  const panelPages = profilePages("bot", "panel");
  const foldsInto = (entry: ProfileTab) => own.find((item) => sameLabel(item.label, entry.label))?.id;
  const features = [...panelPages.filter((entry) => !foldsInto(entry)), ...live];
  const folded = (id: string) => panelPages.filter((entry) => foldsInto(entry) === id);
  const tabs = uniqueTabs([...own, ...features.map((entry) => ({ id: entry.id, label: entry.label }))]);
  const liveIds = live.map((entry) => entry.id).join(" ");
  useEffect(() => { setLivePanelTabs(liveIds ? liveIds.split(" ") : []); }, [liveIds]);
  useEffect(() => () => setLivePanelTabs([]), []);
  const folding = panelPages.find((entry) => entry.id === tab);
  const current = tabs.some((item) => item.id === tab) ? tab : folding ? foldsInto(folding) ?? "activity" : "activity";
  const feature = features.find((entry) => entry.id === current);
  useEffect(() => { menu.close(); }, [bot.id]);
  // Each bot's panel opens on the tab it was left on (Screen for one at work), also after a restart.
  useEffect(() => { const saved = lastTab(bot.id); if (saved && saved !== tab) setTab(saved); }, [bot.id]);
  const select = (next: string) => { keepTab(bot.id, next); setTab(next); };

  function escape(event: KeyboardEvent<HTMLElement>) {
    // Menus, fields and dialogs inside the panel own their Escape.
    if (event.key !== "Escape" || event.defaultPrevented || (event.target as Element).closest("dialog")) return;
    event.preventDefault();
    shell.focusComposer();
  }
  const crew = window.desktop.crew;
  const render = (entry: ProfileTab) => <Fragment key={entry.id}>{entry.render(pageProps)}</Fragment>;

  return <aside className="workspace-pane crew-bp" aria-label={t("shellui.panel.label", { name: bot.name })} onKeyDown={escape}>
    {/* Who it is in one row: a 36px face, name and role, the model muted under them; the gear and menu beside; the tabs follow at once. */}
    <header className="crew-bp-hero">
      {/* The face opens the look picker in place; name and role are edited where they are (Enter saves, Escape cancels). */}
      <span className="crew-bp-avatar relative flex">
        <AvatarPicker bot={bot} value={bot.avatar} size={36} triggerLabel={t("shellui.panel.editAvatarNamed", { name: bot.name })}
          onChange={(avatar, color) => void shell.run(() => crew.patchBot(bot.id, color ? { avatar, color } : { avatar }))} />
        {shell.crewSettings?.chiefId === bot.id && <ChiefBadge size={14} />}
      </span>
      <div className="crew-bp-ident">
        <h2>
          {editing === "name" ? <RenameField value={bot.name} label={t("shellui.threads.renameNamed", { name: bot.name })} save={(name) => { setEditing(null); void shell.run(() => crew.patchBot(bot.id, { name })); }} cancel={() => setEditing(null)} />
            : <button type="button" className="crew-bp-edit" title={t("shellui.menu.rename")} onClick={() => setEditing("name")}>{bot.name}</button>}
          {editing === "role" ? <RenameField value={bot.role} label={t("roster.panel.editRole", { name: bot.name })} save={(role) => { setEditing(null); void shell.run(() => crew.patchBot(bot.id, { role })); }} cancel={() => setEditing(null)} />
            : <button type="button" className="crew-bp-edit crew-bp-role" onClick={() => setEditing("role")} aria-label={t("roster.panel.editRole", { name: bot.name })}>{bot.role || t("roster.panel.addRole")}</button>}
        </h2>
        <p className="crew-bp-model">{shell.crewSettings?.chiefId === bot.id && <><ChiefLabel /><span aria-hidden="true"> · </span></>}<ModelName id={bot.model} /></p>
      </div>
      <div className="crew-bp-corner">
        <IconButton label={t("shellui.panel.settings")} icon={<Settings size={15} />} onClick={() => shell.openSettings(bot.id)} />
        {/* Close folds the pane away, as the header's own panel toggle does. */}
        <IconButton label={t("roster.panel.close")} icon={<X size={15} />} onClick={() => document.getElementById("workspace-panel-toggle")?.click()} />
        <IconButton label={t("shellui.profile.more")} icon={<MoreHorizontal size={15} />} aria-haspopup="menu" aria-expanded={!!menu.anchor}
          onClick={(event) => menu.toggle(event.currentTarget)} />
      </div>
    </header>
    {menu.anchor && <Menu label={t("crew.sidebar.actions", { name: bot.name })} anchor={menu.anchor} align="end" close={menu.close} entries={botMenuEntries(bot, pageProps, shell)} />}
    {/* The bot's state, said once here (and in its sidebar row): no sentence, one Resume. */}
    {bot.paused && <p className="crew-bp-paused" role="status">
      <span>{t("shellui.app.paused")}</span>
      <button type="button" className="crew-bp-link" onClick={() => void shell.run(() => crew.setFlags(chat, { paused: false }))}>{t("shellui.manage.resume")}</button>
    </p>}
    <div className="crew-bp-tabs">
      <Tabs tabs={tabs} selected={current} onSelect={select} label={t("shellui.panel.sections", { name: bot.name })} idBase="crew-bp" />
    </div>
    <div id={tabPanelId("crew-bp", current)} role="tabpanel" aria-labelledby={tabId("crew-bp", current)} className="crew-bp-body">
      {feature ? render(feature)
        // The Files feature's Library (working folder, pages, apps, the bot's files 20 at a time, team files) is the Library tab.
        : current === "files" ? <div className="crew-bp-stack">{folded("files").map(render)}</div>
        : <>
          {current === "threads" ? <ThreadsTab bot={bot} /> : <ActivityTab bot={bot} />}
          {folded(current).map(render)}
        </>}
    </div>
  </aside>;
}
