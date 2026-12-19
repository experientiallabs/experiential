import { Fragment, useEffect, useRef, useState, type KeyboardEvent } from "react";
import { MoreHorizontal, Settings } from "lucide-react";
import type { ConnectorStatus, Conversation, CrewBot, SkillRef } from "../../../shared.js";
import { ChiefBadge, ChiefLabel } from "../ChiefBadge.js";
import { BotAvatar, avatarState } from "../Avatar.js";
import { ChatMenu, type MenuAction } from "../ChatMenu.js";
import { IconButton, ModelName, tabPanelId, Tabs } from "../../ui/index.js";
import { tabId } from "../../ui/Tabs.js";
import { uniqueTabs } from "../TabRow.js";
import { onOpenProfileTab, profileTabs } from "../slots/profile-tabs.js";
import type { ProfileTab } from "../slots/types.js";
import { useCrewShell, type CrewPanelTab } from "../shell.js";
import { useCrewView } from "../view.js";
import { ActivityTab } from "./ActivityTab.js";
import { LibraryTab } from "./LibraryTab.js";
import { ThreadsTab } from "./ThreadsTab.js";
import { t, useT } from "../locales/use-locale.js";

export interface BotPanelProps {
  bot: CrewBot; conversation: Conversation | undefined; connectors: ConnectorStatus[]; files: { path: string }[];
  canRun: boolean; launch: (skill: SkillRef) => void; openFile: (path: string) => void;
  /** Kept for BotProfile's callers; the panel edits through Settings. */
  edit: () => void;
  /** Kept for BotProfile's callers; Delete goes through `shell.removeBot`, which offers Undo. */
  remove: () => void;
  changed: (problem?: string) => void;
  tab: CrewPanelTab; setTab(tab: CrewPanelTab): void;
}

/** The panel's own tabs, labelled in the window's language. */
const builtIn = (): { id: CrewPanelTab; label: string }[] => (["activity", "threads", "library", "about"] as const).map((id) => ({ id, label: t(`shellui.panel.tab.${id}`) }));

const sameLabel = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase();

function About({ bot, conversation, connectors }: Pick<BotPanelProps, "bot" | "conversation" | "connectors">) {
  const t = useT();
  const shell = useCrewShell();
  const chosen = new Set(conversation?.connectors?.map((choice) => choice.id) ?? []);
  const names = connectors.filter((row) => chosen.has(row.id)).map((row) => row.name);
  return <div className="crew-bp-stack">
    <section aria-label={t("crew.profile.personality")}>
      <div className="crew-bp-heading"><h3>{t("crew.profile.personality")}</h3>
        <button type="button" className="crew-bp-link" aria-label={t("shellui.panel.editInstructions")} onClick={() => shell.openSettings(bot.id, "instructions")}>{t("common.edit")}</button></div>
      <p className="crew-profile-personality">{bot.personality || t("crew.profile.noPersonality")}</p>
    </section>
    <dl className="crew-bp-facts">
      <dt>{t("shellui.settings.row.role")}</dt><dd>{bot.role || t("shellui.settings.summary.none")}</dd>
      <dt>{t("shellui.settings.row.model")}</dt><dd><ModelName id={bot.model} /></dd>
      <dt>{t("crew.profile.connectors")}</dt><dd>{names.length ? names.join(", ") : t("shellui.settings.summary.none")}</dd>
    </dl>
  </div>;
}

/** The right-hand panel for an open bot: who it is, then Activity, Threads, Library, About and feature tabs. */
export function BotPanel(props: BotPanelProps) {
  const t = useT();
  const { bot, tab, setTab } = props;
  const shell = useCrewShell();
  const view = useCrewView();
  const [extra, setExtra] = useState<string | null>(null);
  const [menu, setMenu] = useState<{ left: number; top: number; right: number; bottom: number } | null>(null);
  const all = profileTabs.entries().filter((entry) => entry.appliesTo.includes("bot"));
  const own = builtIn();
  // A feature tab named like a panel tab ("Library") folds into it: one tab per name.
  const foldsInto = (entry: ProfileTab) => entry.inLibrary ? "library" : own.find((tab) => sameLabel(tab.label, entry.label))?.id;
  const features = all.filter((entry) => !foldsInto(entry));
  const folded = (id: CrewPanelTab) => all.filter((entry) => foldsInto(entry) === id);
  const tabs = uniqueTabs([...own, ...features.map((entry) => ({ id: entry.id, label: entry.label }))]);
  const feature = features.find((entry) => entry.id === extra);
  const current = feature ? feature.id : tab;
  // A tab the shell opens wins over a feature tab chosen before.
  useEffect(() => { setExtra(null); }, [tab]);
  useEffect(() => { setExtra(null); setMenu(null); }, [bot.id]);
  // `openProfileTab(id)` from a feature (Memory, Skills, ...) opens that tab here.
  const opener = useRef<(id: string) => void>(() => {});
  opener.current = (id) => {
    const entry = all.find((candidate) => candidate.id === id);
    const target = entry ? foldsInto(entry) ?? entry.id : id;
    if (tabs.some((candidate) => candidate.id === target)) choose(target);
  };
  useEffect(() => onOpenProfileTab((id) => opener.current(id)), []);

  const crew = window.desktop.crew, chat = { kind: "bot" as const, id: bot.id };
  const actions: MenuAction[] = [
    { id: "thread", label: t("shellui.threads.new"), run: () => void shell.newThread(bot.id) },
    { id: "pause", label: bot.paused ? t("shellui.manage.resume") : t("shellui.settings.row.pause"), run: () => void shell.run(() => crew.setFlags(chat, { paused: !bot.paused })) },
    { id: "duplicate", label: t("crew.sidebar.duplicate"), run: () => void shell.run(async () => { const copy = await crew.duplicateBot(bot.id); view.select({ kind: "bot", id: copy.id }); }) },
    { id: "archive", label: t("shellui.settings.row.archive"), run: () => void shell.run(() => crew.archiveBot(bot.id, true)) },
    { id: "delete", label: t("shellui.settings.row.delete"), danger: true, separated: true, run: () => shell.removeBot(bot) },
  ];

  function choose(id: string) {
    const entry = all.find((candidate) => candidate.id === id);
    const target = entry ? foldsInto(entry) ?? id : id;
    if (own.some((entry) => entry.id === target)) { setExtra(null); setTab(target as CrewPanelTab); }
    else if (features.some((entry) => entry.id === target)) setExtra(target);
  }
  function escape(event: KeyboardEvent<HTMLElement>) {
    // Menus, fields and dialogs inside the panel own their Escape.
    if (event.key !== "Escape" || event.defaultPrevented || (event.target as Element).closest("dialog")) return;
    event.preventDefault();
    shell.focusComposer();
  }

  return <aside className="workspace-pane crew-bp" aria-label={t("shellui.panel.label", { name: bot.name })} onKeyDown={escape}>
    <div className="crew-bp-corner">
      <IconButton label={t("shellui.panel.settings")} icon={<Settings size={15} />} onClick={() => shell.openSettings(bot.id)} />
      <IconButton label={t("shellui.profile.more")} icon={<MoreHorizontal size={15} />} aria-haspopup="menu" aria-expanded={!!menu}
        onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMenu(menu ? null : { left: box.left, top: box.top, right: box.right, bottom: box.bottom }); }} />
    </div>
    {menu && <ChatMenu label={t("crew.sidebar.actions", { name: bot.name })} at={menu} align="end" actions={actions} close={() => setMenu(null)} />}
    <header className="crew-bp-hero">
      <button type="button" className="crew-bp-avatar" aria-label={t("shellui.panel.editAvatarNamed", { name: bot.name })} title={t("shellui.panel.editAvatar")} onClick={() => shell.openSettings(bot.id, "identity")}>
        <span className="relative flex"><BotAvatar bot={bot} size={64} state={bot.paused ? undefined : avatarState(view.activity(chat))} />{shell.crewSettings?.chiefId === bot.id && <ChiefBadge size={20} />}</span>
      </button>
      <h2>{bot.name}</h2>
      {shell.crewSettings?.chiefId === bot.id && <ChiefLabel />}
      {bot.role && <p className="crew-bp-role">{bot.role}</p>}
      <ModelName id={bot.model} className="crew-bp-model" />
      {/* The bot's state, said once here (and in its sidebar row): no sentence, one Resume. */}
      {bot.paused && <p className="crew-bp-paused" role="status">
        <span>{t("shellui.app.paused")}</span>
        <button type="button" className="crew-bp-link" onClick={() => void shell.run(() => crew.setFlags(chat, { paused: false }))}>{t("shellui.manage.resume")}</button>
      </p>}
    </header>
    <div className="crew-bp-tabs">
      <Tabs tabs={tabs} selected={current} onSelect={choose} label={t("shellui.panel.sections", { name: bot.name })} idBase="crew-bp" />
    </div>
    <div id={tabPanelId("crew-bp", current)} role="tabpanel" aria-labelledby={tabId("crew-bp", current)} className="crew-bp-body">
      {feature ? <Fragment key={feature.id}>{feature.render({ chat, bot, view })}</Fragment>
        : tab === "library" ? <LibraryTab {...props} filesSection={folded("library").map((entry) => <Fragment key={entry.id}>{entry.render({ chat, bot, view })}</Fragment>)} />
        : <>
          {tab === "activity" ? <ActivityTab bot={bot} /> : tab === "threads" ? <ThreadsTab bot={bot} /> : <About bot={bot} conversation={props.conversation} connectors={props.connectors} />}
          {folded(tab).map((entry) => <Fragment key={entry.id}>{entry.render({ chat, bot, view })}</Fragment>)}
        </>}
    </div>
  </aside>;
}
