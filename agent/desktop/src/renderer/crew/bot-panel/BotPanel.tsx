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

const builtIn: { id: CrewPanelTab; label: string }[] = [
  { id: "activity", label: "Activity" }, { id: "threads", label: "Threads" }, { id: "library", label: "Library" }, { id: "about", label: "About" },
];

function About({ bot, conversation, connectors }: Pick<BotPanelProps, "bot" | "conversation" | "connectors">) {
  const shell = useCrewShell();
  const modelName = useModelName();
  const chosen = new Set(conversation?.connectors?.map((choice) => choice.id) ?? []);
  const names = connectors.filter((row) => chosen.has(row.id)).map((row) => row.name);
  return <div className="crew-bp-stack">
    <section aria-label="Personality">
      <div className="crew-bp-heading"><h3>Personality</h3>
        <button type="button" className="crew-bp-link" aria-label="Edit instructions" onClick={() => shell.openSettings(bot.id, "instructions")}>Edit</button></div>
      <p className="crew-profile-personality">{bot.personality || "No standing instructions yet."}</p>
    </section>
    <dl className="crew-bp-facts">
      <dt>Role</dt><dd>{bot.role || "None"}</dd>
      <dt>Model</dt><dd title={bot.model}>{modelName(bot.model)}</dd>
      <dt>Connectors</dt><dd>{names.length ? names.join(", ") : "None"}</dd>
    </dl>
  </div>;
}

/** The right-hand panel for an open bot: who it is, then Activity, Threads, Library, About and feature tabs. */
export function BotPanel(props: BotPanelProps) {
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
  const tabs = [...builtIn, ...features.map((entry) => ({ id: entry.id, label: entry.label }))];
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
    { id: "thread", label: "New thread", run: () => void shell.newThread(bot.id) },
    { id: "pause", label: bot.paused ? "Resume" : "Pause", run: () => void shell.run(() => crew.setFlags(chat, { paused: !bot.paused })) },
    { id: "duplicate", label: "Duplicate", run: () => void shell.run(async () => { const copy = await crew.duplicateBot(bot.id); view.select({ kind: "bot", id: copy.id }); }) },
    { id: "archive", label: "Archive", run: () => void shell.run(() => crew.archiveBot(bot.id, true)) },
    { id: "delete", label: "Delete", danger: true, separated: true, run: () => shell.removeBot(bot) },
  ];

  function choose(id: string) {
    const target = library.some((entry) => entry.id === id) ? "library" : id;
    if (builtIn.some((entry) => entry.id === target)) { setExtra(null); setTab(target as CrewPanelTab); }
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

  return <aside className="workspace-pane crew-bp" aria-label={`${bot.name} panel`} onKeyDown={escape}>
    <div className="crew-bp-corner">
      <button type="button" className="icon-button" aria-label="Settings" title="Settings" onClick={() => shell.openSettings(bot.id)}><Settings size={15} /></button>
      <button type="button" className="icon-button" aria-label="More" title="More" aria-haspopup="menu" aria-expanded={!!menu}
        onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMenu({ x: box.left - 150, y: box.bottom + 4 }); }}><MoreHorizontal size={15} /></button>
    </div>
    {menu && <ChatMenu label={`${bot.name} actions`} at={menu} actions={actions} close={() => setMenu(null)} />}
    <header className="crew-bp-hero">
      <button type="button" className="crew-bp-avatar" aria-label={`Edit ${bot.name}'s avatar`} title="Edit avatar" onClick={() => shell.openSettings(bot.id, "identity")}>
        <span className="relative flex"><BotAvatar bot={bot} size={64} state={avatarState(view.activity(chat))} />{shell.crewSettings?.chiefId === bot.id && <ChiefBadge size={20} />}</span>
      </button>
      <h2>{bot.name}</h2>
      {shell.crewSettings?.chiefId === bot.id && <ChiefLabel />}
      {bot.role && <p className="crew-bp-role">{bot.role}</p>}
      <p className="crew-bp-model" title={bot.model}>{modelName(bot.model)}</p>
    </header>
    {bot.paused && <div className="crew-bp-paused" role="status">
      <span>Paused. Messages wait until you resume.</span>
      <button type="button" className="crew-bp-link" onClick={() => void shell.run(() => crew.setFlags(chat, { paused: false }))}>Resume</button>
    </div>}
    <div ref={tablist} className="crew-bp-tabs" role="tablist" aria-label={`${bot.name} sections`} onKeyDown={arrows}>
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
