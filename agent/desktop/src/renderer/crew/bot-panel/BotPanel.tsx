import { Fragment, useEffect, useRef, useState, type KeyboardEvent } from "react";
import { MoreHorizontal, Settings } from "lucide-react";
import type { ConnectorStatus, Conversation, CrewBot, SkillRef } from "../../../shared.js";
import { ChiefBadge, ChiefLabel } from "../ChiefBadge.js";
import { BotAvatar, avatarState } from "../Avatar.js";
import { ChatMenu, type MenuAction } from "../ChatMenu.js";
import { useModelName } from "../../components/ModelPicker.js";
import { onOpenProfileTab, profileTabs } from "../slots/profile-tabs.js";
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

function About({ bot, conversation, connectors }: Pick<BotPanelProps, "bot" | "conversation" | "connectors">) {
  const t = useT();
  const shell = useCrewShell();
  const modelName = useModelName();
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
      <dt>{t("shellui.settings.row.model")}</dt><dd title={bot.model}>{modelName(bot.model)}</dd>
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
  const modelName = useModelName();
  const [extra, setExtra] = useState<string | null>(null);
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const tablist = useRef<HTMLDivElement>(null);
  const botTabs = profileTabs.entries().filter((entry) => entry.appliesTo.includes("bot"));
  // A feature's bot files join the Library tab; the rest are tabs of their own.
  const library = botTabs.filter((entry) => entry.inLibrary);
  const features = botTabs.filter((entry) => !entry.inLibrary);
  const tabs = [...builtIn(), ...features.map((entry) => ({ id: entry.id, label: entry.label }))];
  const feature = features.find((entry) => entry.id === extra);
  const current = feature ? feature.id : tab;
  // A tab the shell opens wins over a feature tab chosen before.
  useEffect(() => { setExtra(null); }, [tab]);
  useEffect(() => { setExtra(null); setMenu(null); }, [bot.id]);
  // A feature asked for a tab (Memory from a bot's menu, say): open it here.
  const chooseRef = useRef<(id: string) => void>(() => {});
  useEffect(() => onOpenProfileTab((id) => chooseRef.current(id)), []);

  const crew = window.desktop.crew, chat = { kind: "bot" as const, id: bot.id };
  const actions: MenuAction[] = [
    { id: "thread", label: t("shellui.threads.new"), run: () => void shell.newThread(bot.id) },
    { id: "pause", label: bot.paused ? t("shellui.manage.resume") : t("shellui.settings.row.pause"), run: () => void shell.run(() => crew.setFlags(chat, { paused: !bot.paused })) },
    { id: "duplicate", label: t("crew.sidebar.duplicate"), run: () => void shell.run(async () => { const copy = await crew.duplicateBot(bot.id); view.select({ kind: "bot", id: copy.id }); }) },
    { id: "archive", label: t("shellui.settings.row.archive"), run: () => void shell.run(() => crew.archiveBot(bot.id, true)) },
    { id: "delete", label: t("shellui.settings.row.delete"), danger: true, separated: true, run: () => shell.removeBot(bot) },
  ];

  function choose(id: string) {
    const target = library.some((entry) => entry.id === id) ? "library" : id;
    if (builtIn().some((entry) => entry.id === target)) { setExtra(null); setTab(target as CrewPanelTab); }
    else if (features.some((entry) => entry.id === target)) setExtra(target);
  }
  chooseRef.current = choose;
  function arrows(event: KeyboardEvent<HTMLDivElement>) {
    const index = tabs.findIndex((entry) => entry.id === current);
    const next = event.key === "ArrowRight" ? index + 1 : event.key === "ArrowLeft" ? index - 1 : event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : null;
    if (next === null) return;
    event.preventDefault();
    const target = tabs[(next + tabs.length) % tabs.length]!;
    choose(target.id);
    tablist.current?.querySelector<HTMLButtonElement>(`#crew-bp-tab-${target.id}`)?.focus();
  }
  function escape(event: KeyboardEvent<HTMLElement>) {
    // Menus, fields and dialogs inside the panel own their Escape.
    if (event.key !== "Escape" || event.defaultPrevented || (event.target as Element).closest("dialog")) return;
    event.preventDefault();
    shell.focusComposer();
  }

  return <aside className="workspace-pane crew-bp" aria-label={t("shellui.panel.label", { name: bot.name })} onKeyDown={escape}>
    <div className="crew-bp-corner">
      <button type="button" className="icon-button" aria-label={t("shellui.panel.settings")} title={t("shellui.panel.settings")} onClick={() => shell.openSettings(bot.id)}><Settings size={15} /></button>
      <button type="button" className="icon-button" aria-label={t("shellui.profile.more")} title={t("shellui.profile.more")} aria-haspopup="menu" aria-expanded={!!menu}
        onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMenu({ x: box.left - 150, y: box.bottom + 4 }); }}><MoreHorizontal size={15} /></button>
    </div>
    {menu && <ChatMenu label={t("crew.sidebar.actions", { name: bot.name })} at={menu} actions={actions} close={() => setMenu(null)} />}
    <header className="crew-bp-hero">
      <button type="button" className="crew-bp-avatar" aria-label={t("shellui.panel.editAvatarNamed", { name: bot.name })} title={t("shellui.panel.editAvatar")} onClick={() => shell.openSettings(bot.id, "identity")}>
        <span className="relative flex"><BotAvatar bot={bot} size={64} state={avatarState(view.activity(chat))} />{shell.crewSettings?.chiefId === bot.id && <ChiefBadge size={20} />}</span>
      </button>
      <h2>{bot.name}</h2>
      {shell.crewSettings?.chiefId === bot.id && <ChiefLabel />}
      {bot.role && <p className="crew-bp-role">{bot.role}</p>}
      <p className="crew-bp-model" title={bot.model}>{modelName(bot.model)}</p>
    </header>
    {bot.paused && <div className="crew-bp-paused" role="status">
      <span>{t("shellui.panel.pausedNote")}</span>
      <button type="button" className="crew-bp-link" onClick={() => void shell.run(() => crew.setFlags(chat, { paused: false }))}>{t("shellui.manage.resume")}</button>
    </div>}
    <div ref={tablist} className="crew-bp-tabs" role="tablist" aria-label={t("shellui.panel.sections", { name: bot.name })} onKeyDown={arrows}>
      {tabs.map((entry) => <button key={entry.id} type="button" role="tab" id={`crew-bp-tab-${entry.id}`} aria-selected={current === entry.id}
        aria-controls="crew-bp-tabpanel" tabIndex={current === entry.id ? 0 : -1} onClick={() => choose(entry.id)}>{entry.label}</button>)}
    </div>
    <div id="crew-bp-tabpanel" role="tabpanel" aria-labelledby={`crew-bp-tab-${current}`} className="crew-bp-body">
      {feature ? <Fragment key={feature.id}>{feature.render({ chat, bot, view })}</Fragment>
        : tab === "activity" ? <ActivityTab bot={bot} />
        : tab === "threads" ? <ThreadsTab bot={bot} />
        : tab === "library" ? <LibraryTab {...props} files={library.length ? null : props.files}>
          {library.map((entry) => <Fragment key={entry.id}>{entry.render({ chat, bot, view })}</Fragment>)}
        </LibraryTab>
        : <About bot={bot} conversation={props.conversation} connectors={props.connectors} />}
    </div>
  </aside>;
}
