import { Fragment, useCallback, useState, type MouseEvent, type ReactNode } from "react";
import { MoreHorizontal, Plus } from "lucide-react";
import type { CrewBot, CrewChannel, CrewChat, CrewChatKind, CrewRoster } from "../../shared.js";
import { BotAvatar, ChannelAvatar, avatarState } from "./Avatar.js";
import { ChatMenu, type MenuAction } from "./ChatMenu.js";
import { useModelName } from "../components/ModelPicker.js";
import { chatMenuItems } from "./slots/chat-menu.js";
import { sidebarSections } from "./slots/sidebar.js";
import type { CrewActivity, CrewView } from "./slots/types.js";

export function chatConversation(roster: CrewRoster, chat: CrewChat | null): string | null {
  if (!chat) return null;
  const owner = chat.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : roster.channels.find((channel) => channel.id === chat.id);
  return owner ? chat.thread ?? owner.conversationId : null;
}

/** Pinned first, then in the order they were made. */
const byPin = <T extends { pinned: boolean }>(records: readonly T[]) => [...records].sort((a, b) => Number(b.pinned) - Number(a.pinned));

/** A titled sidebar group with an add button, the shape of Bots and Channels; feature sections may use it. */
export function Section({ title, add, addLabel, children }: { title: string; add?: () => void; addLabel?: string; children: ReactNode }) {
  return <section className="crew-section" aria-label={title}>
    <div className="sidebar-group-heading"><h2 className="pl-2">{title}</h2>{add && <button className="icon-button" aria-label={addLabel} title={addLabel} onClick={add}><Plus size={15} /></button>}</div>
    <div className="flex flex-col gap-0.5">{children}</div>
  </section>;
}

/** The words a row's label and subtitle use for its activity. */
function describe(activity: CrewActivity): { label: string; line: string | null } {
  if (activity.awaitingApproval) return { label: ", waiting for your approval", line: "Waiting for approval" };
  if (activity.working) return { label: ", working", line: "Working..." };
  if (activity.queued) return { label: ", queued", line: "Queued" };
  return { label: activity.unread ? ", new reply" : "", line: null };
}

/** What a chat's menu offers. The app's own actions first, then the features'. */
export interface ChatActions {
  edit(chat: CrewChat): void;
  duplicate(bot: CrewBot): void;
  remove(chat: CrewChat): void;
}

export function CrewSidebar({ view, newBot, newChannel, actions }: { view: CrewView; newBot: () => void; newChannel: () => void; actions: ChatActions }) {
  const { roster, selected } = view;
  const modelName = useModelName();
  const [showHidden, setShowHidden] = useState(false);
  const [menu, setMenu] = useState<{ kind: CrewChatKind; record: CrewBot | CrewChannel; at: { x: number; y: number } } | null>(null);
  const closeMenu = useCallback(() => setMenu(null), []);
  const name = (id: string) => roster.bots.find((bot) => bot.id === id)?.name ?? "";
  const isSelected = (kind: CrewChatKind, id: string) => selected?.kind === kind && selected.id === id;
  const flag = (chat: CrewChat, flags: { pinned?: boolean; hidden?: boolean }) => void window.desktop.crew.setFlags(chat, flags).then(view.refresh, (error: Error) => view.report(error.message));

  function menuActions(kind: CrewChatKind, record: CrewBot | CrewChannel): MenuAction[] {
    const chat = { kind, id: record.id };
    const own: MenuAction[] = [
      { id: "edit", label: "Edit", run: () => actions.edit(chat) },
      ...(kind === "bot" ? [{ id: "duplicate", label: "Duplicate", run: () => actions.duplicate(record as CrewBot) }] : []),
      { id: "pin", label: record.pinned ? "Unpin" : "Pin", run: () => flag(chat, { pinned: !record.pinned }) },
      ...(kind === "bot" ? [{ id: "hide", label: (record as CrewBot).hidden ? "Show in sidebar" : "Hide from sidebar", run: () => flag(chat, { hidden: !(record as CrewBot).hidden }) }] : []),
    ];
    const added = chatMenuItems.entries().filter((item) => (item.appliesTo ?? ["bot"]).includes(kind) && !item.hidden?.(record, view))
      .map((item, index): MenuAction => ({ id: `feature-${item.id}`, label: item.label, separated: index === 0, run: () => {
        void Promise.resolve().then(() => item.run(record, view)).catch((error: Error) => view.report(error.message));
      } }));
    return [...own, ...added, { id: "remove", label: "Remove", danger: true, separated: true, run: () => actions.remove(chat) }];
  }

  function row(kind: CrewChatKind, record: CrewBot | CrewChannel, title: string, subtitle: string, avatar: ReactNode, hidden = false) {
    const activity = view.activity({ kind, id: record.id });
    const { label, line } = describe(activity);
    const open = (event: MouseEvent) => {
      event.preventDefault();
      const box = (event.currentTarget as HTMLElement).getBoundingClientRect();
      setMenu({ kind, record, at: event.type === "contextmenu" && event.clientX ? { x: event.clientX, y: event.clientY } : { x: box.right - 8, y: box.bottom } });
    };
    return <div key={record.id} className="crew-row-wrap group relative" onContextMenu={open}>
      <button className="crew-row" data-hidden={hidden ? "" : undefined} aria-current={isSelected(kind, record.id) ? "page" : undefined}
        onClick={() => view.select({ kind, id: record.id })} aria-label={`${title}${label}`}
        onKeyDown={(event) => { if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) open(event as unknown as MouseEvent); }}>
        {avatar}
        <span className="crew-row-copy"><strong>{title}</strong><span>{line ?? subtitle}</span></span>
        {activity.unread && !activity.working && !isSelected(kind, record.id) && <span className="crew-unread" aria-hidden="true" />}
      </button>
      <button className="crew-row-more icon-button" aria-label={`${title} actions`} aria-haspopup="menu" onClick={open}><MoreHorizontal size={14} /></button>
    </div>;
  }
  const botRow = (bot: CrewBot) => row("bot", bot, bot.name, bot.role || modelName(bot.model),
    <BotAvatar bot={bot} size={30} state={avatarState(view.activity({ kind: "bot", id: bot.id }))} />, bot.hidden);
  const visible = byPin(roster.bots.filter((bot) => !bot.hidden));
  const hidden = roster.bots.filter((bot) => bot.hidden);
  return <nav className="sidebar-navigation min-h-0 overflow-y-auto" aria-label="Crew">
    <Section title="Bots" add={newBot} addLabel="New bot">
      {roster.bots.length ? visible.map(botRow) : <p className="px-2 py-1 text-xs text-muted">No bots yet.</p>}
      {hidden.length > 0 && <button className="crew-hidden-toggle" aria-expanded={showHidden} onClick={() => setShowHidden(!showHidden)}>
        {showHidden ? "Hide hidden bots" : `${hidden.length} hidden ${hidden.length === 1 ? "bot" : "bots"}`}</button>}
      {showHidden && hidden.map(botRow)}
    </Section>
    <Section title="Channels" add={newChannel} addLabel="New channel">
      {roster.channels.length ? byPin(roster.channels).map((channel) => row("channel", channel, channel.name,
        [name(channel.leadId), ...channel.memberIds.map(name)].filter(Boolean).join(", "),
        <ChannelAvatar size={30} state={avatarState(view.activity({ kind: "channel", id: channel.id }))} />))
        : <p className="px-2 py-1 text-xs leading-5 text-muted">A channel is a group chat where a lead bot hands work to the others.</p>}
    </Section>
    {sidebarSections.entries().map((section) => <Fragment key={section.id}>{section.render(view)}</Fragment>)}
    {menu && <ChatMenu label={`${menu.kind === "bot" ? (menu.record as CrewBot).name : (menu.record as CrewChannel).name} actions`} at={menu.at}
      actions={menuActions(menu.kind, menu.record)} close={closeMenu} />}
  </nav>;
}
