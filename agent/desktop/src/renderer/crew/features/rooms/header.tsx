import { ChevronDown, ListTree, MessageSquare, MoreHorizontal, Plus } from "lucide-react";
import { useEffect } from "react";
import type { CrewBot, CrewChannel, CrewResponder } from "../../../../shared.js";
import { CONTEXT_WARNING_TOKENS } from "../../../../crew-rooms.js";
import { BotAvatar } from "../../Avatar.js";
import { IconButton, Menu, useMenu, type MenuEntry } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { setFeed, useFeed } from "./feed-state.js";
import { channelMembers, description, faces, isDm, threadName, tokensLabel } from "./model.js";
import { openThread, reloadThreads, roomsApi, useRoomState, useThreads } from "./store.js";
import { threadActions, useTurnLimit } from "./thread-actions.js";
import { currentLocale, useT } from "../../locales/use-locale.js";

/** Saves who answers; choosing another lead makes the old lead a member. */
export async function saveResponder(view: CrewView, channel: CrewChannel, responder: CrewResponder, leadId = channel.leadId): Promise<void> {
  const memberIds = [channel.leadId, ...channel.memberIds].filter((id) => id !== leadId);
  try {
    await window.desktop.crew.saveChannel(channel.id, { name: channel.name, leadId, memberIds, instructions: channel.instructions, folder: channel.folder, responder });
    await view.refresh();
  } catch (error) { view.report((error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "")); }
}

function Faces({ members, channel, view }: { members: CrewBot[]; channel: CrewChannel; view: CrewView }) {
  const t = useT();
  const room = useRoomState(channel.id, openThread(view));
  // A member busy in another chat shows so here: its answer in this channel waits until it is free.
  const elsewhere = new Set(members.filter((bot) => view.activity({ kind: "bot", id: bot.id }).working).map((bot) => bot.id));
  const list = faces(members, room, elsewhere);
  const shown = list.slice(0, 3), more = list.length - shown.length;
  return <span className="crew-room-faces" role="group" aria-label={t("teams.rooms.botsIn", { count: list.length, name: channel.name })}>
    {shown.map((face) => {
      const tokens = room?.context[face.bot.id] ?? 0;
      const title = tokens >= CONTEXT_WARNING_TOKENS ? t("teams.rooms.faceContext", { title: face.title, tokens: tokensLabel(tokens) }) : face.title;
      // Working is the avatar's own status dot, as in the sidebar; held faces are dimmed.
      return <button key={face.bot.id} type="button" className="crew-room-face" data-state={face.state} title={title} aria-label={t("teams.rooms.faceLabel", { title })}
        onClick={() => view.openSettings({ kind: "bot", id: face.bot.id })}>
        <BotAvatar bot={face.bot} size={24} state={face.state === "working" ? "working" : undefined} />
      </button>;
    })}
    {more > 0 && <span className="crew-room-face-more" title={list.slice(3).map((face) => face.title).join("\n")}>+{more}</span>}
  </span>;
}

/** The thread picker: Main and the channel's other threads, and New thread. Shown once there are two. */
function ThreadPicker({ view, channel }: { view: CrewView; channel: CrewChannel }) {
  const t = useT();
  const threads = useThreads(channel.id);
  const picker = useMenu();
  const actionsMenu = useMenu();
  const room = useRoomState(channel.id, openThread(view));
  const turnLimit = useTurnLimit();
  const list = Array.isArray(threads) ? threads.filter((thread) => !thread.archivedAt) : [];
  if (list.length < 2) return null;
  const open = openThread(view);
  const current = list.find((thread) => thread.conversationId === open);
  const select = (conversationId: string) => view.select({ kind: "channel", id: channel.id, ...(conversationId === channel.conversationId ? {} : { thread: conversationId }) });
  const entries: MenuEntry[] = [
    ...list.map((thread): MenuEntry => ({ id: thread.conversationId, label: threadName(thread), checked: thread.conversationId === open, run: () => select(thread.conversationId) })),
    { kind: "separator", id: "sep-new" },
    { id: "new", label: t("teams.rooms.newThread"), icon: <Plus size={15} />, run: () => void roomsApi.newThread(channel.id).then((made) => { reloadThreads(channel.id); select(made.conversationId); }, (error: Error) => view.report(error.message)) },
  ];
  const name = current ? threadName(current) : t("teams.rooms.main");
  return <>
    <button type="button" className="ui-chip crew-room-picker" aria-haspopup="menu" aria-expanded={picker.anchor !== null} aria-label={t("teams.rooms.pickerLabel", { name, count: list.length })}
      onClick={(event) => picker.toggle(event.currentTarget)}>
      <span className="ui-chip-label">{name}</span><span className="text-muted tabular-nums">{list.length}</span><ChevronDown size={14} aria-hidden="true" className="text-muted" />
    </button>
    {picker.anchor && <Menu label={t("teams.rooms.threads")} anchor={picker.anchor} close={picker.close} entries={entries} />}
    {current && <IconButton label={t("teams.rooms.threadActions")} icon={<MoreHorizontal size={15} />} aria-haspopup="menu" aria-expanded={actionsMenu.anchor !== null}
      onClick={(event) => actionsMenu.toggle(event.currentTarget)} />}
    {actionsMenu.anchor && current && <Menu label={t("teams.rooms.threadActions")} anchor={actionsMenu.anchor} align="end" close={actionsMenu.close}
      entries={threadActions(view, channel, current, { defaultMinutes: room?.settings.timeoutMinutes ?? 20, turnLimit })} />}
  </>;
}

/**
 * The header of an open channel: its members' faces and its threads. Find is Cmd/Ctrl+F (and the chat
 * menu); the lead and who answers are in the channel's settings.
 */
export function RoomHeader({ view }: { view: CrewView }) {
  const t = useT();
  const channel = view.channel;
  const feed = useFeed(channel?.id);
  const thread = openThread(view);
  // Opening a thread reads it.
  useEffect(() => { if (channel && thread) void roomsApi.markRead(channel.id, thread).catch(() => {}); }, [channel?.id, thread, view.turns.length]);
  if (!channel) return null;
  const members = channelMembers(channel, view.roster.bots);
  const dm = isDm(channel);
  return <span className="flex min-w-0 items-center gap-1">
    <Faces members={members} channel={channel} view={view} />
    {!dm && description(channel) && <span className="crew-room-description" title={description(channel)}>{description(channel)}</span>}
    {dm ? <span className="truncate text-xs text-muted">{t("teams.rooms.talking", { names: new Intl.ListFormat(currentLocale(), { type: "conjunction" }).format(members.map((bot) => bot.name)) })}</span> : <>
      {!feed && <ThreadPicker view={view} channel={channel} />}
      {/* One toggle: the threads overview or the conversation; the same 32px icon button as the header's others. */}
      <IconButton size={32} className="crew-room-picker" pressed={feed} label={feed ? t("teams.rooms.conversation") : t("teams.rooms.threads")}
        title={feed ? t("teams.rooms.backToConversation") : t("teams.rooms.showThreads")} icon={feed ? <MessageSquare size={16} /> : <ListTree size={16} />}
        onClick={() => { setFeed(channel.id, !feed); void view.refresh().catch(() => {}); }} />
    </>}
  </span>;
}
