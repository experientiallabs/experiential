import { ChevronDown, ListTree, MessageSquare, MoreHorizontal } from "lucide-react";
import { useEffect, useState } from "react";
import type { CrewBot, CrewChannel, CrewResponder } from "../../../../shared.js";
import { CONTEXT_WARNING_TOKENS } from "../../../../crew-rooms.js";
import { BotAvatar } from "../../Avatar.js";
import { ChatMenu, type MenuAction } from "../../ChatMenu.js";
import type { CrewView } from "../../slots/types.js";
import { setFeed, useFeed } from "./feed-state.js";
import { channelMembers, faces, isDm, responderOptions, threadName, tokensLabel } from "./model.js";
import { openThread, reloadThreads, roomsApi, useRoomState, useThreads } from "./store.js";
import { threadActions, useTurnLimit } from "./thread-actions.js";
import { FindToggle } from "./head-tools.js";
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
  const list = faces(members, room);
  const shown = list.slice(0, 3), more = list.length - shown.length;
  return <span className="crew-room-faces" role="group" aria-label={t("teams.rooms.botsIn", { count: list.length, name: channel.name })}>
    {shown.map((face) => {
      const tokens = room?.context[face.bot.id] ?? 0;
      const full = tokens >= CONTEXT_WARNING_TOKENS;
      const title = full ? t("teams.rooms.faceContext", { title: face.title, tokens: tokensLabel(tokens) }) : face.title;
      return <button key={face.bot.id} type="button" className="crew-room-face" data-state={face.state} title={title} aria-label={t("teams.rooms.faceLabel", { title })}
        onClick={() => view.openSettings({ kind: "bot", id: face.bot.id })}>
        <BotAvatar bot={face.bot} size={22} />
        {full && <span className="crew-room-face-badge" aria-hidden="true" />}
      </button>;
    })}
    {more > 0 && <span className="crew-room-face-more" title={list.slice(3).map((face) => face.title).join("\n")}>+{more}</span>}
  </span>;
}

/** The thread picker: Main and the channel's other threads, and New thread. Shown once there are two. */
function ThreadPicker({ view, channel }: { view: CrewView; channel: CrewChannel }) {
  const t = useT();
  const threads = useThreads(channel.id);
  const [at, setAt] = useState<{ x: number; y: number } | null>(null);
  const [actionsAt, setActionsAt] = useState<{ x: number; y: number } | null>(null);
  const room = useRoomState(channel.id, openThread(view));
  const turnLimit = useTurnLimit();
  const list = Array.isArray(threads) ? threads.filter((thread) => !thread.archivedAt) : [];
  if (list.length < 2) return null;
  const open = openThread(view);
  const current = list.find((thread) => thread.conversationId === open);
  const select = (conversationId: string) => view.select({ kind: "channel", id: channel.id, ...(conversationId === channel.conversationId ? {} : { thread: conversationId }) });
  const actions: MenuAction[] = [
    ...list.map((thread): MenuAction => ({ id: thread.conversationId, label: thread.conversationId === open ? t("teams.rooms.threadOpen", { name: threadName(thread) }) : threadName(thread), run: () => select(thread.conversationId) })),
    { id: "new", label: t("teams.rooms.newThread"), separated: true, run: () => void roomsApi.newThread(channel.id).then((made) => { reloadThreads(channel.id); select(made.conversationId); }, (error: Error) => view.report(error.message)) },
  ];
  return <>
    <button type="button" className="crew-room-select crew-room-picker" aria-haspopup="menu" aria-label={t("teams.rooms.pickerLabel", { name: current ? threadName(current) : t("teams.rooms.main"), count: list.length })}
      onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setAt({ x: box.left, y: box.bottom + 4 }); }}>
      <span className="truncate">{current ? threadName(current) : t("teams.rooms.main")}</span><span className="text-muted">{list.length}</span><ChevronDown size={13} />
    </button>
    {at && <ChatMenu label={t("teams.rooms.threads")} at={at} actions={actions} close={() => setAt(null)} />}
    {current && <button type="button" className="icon-button" aria-label={t("teams.rooms.threadActions")} aria-haspopup="menu"
      onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setActionsAt({ x: box.right - 200, y: box.bottom + 4 }); }}><MoreHorizontal size={15} /></button>}
    {actionsAt && current && <ChatMenu label={t("teams.rooms.threadActions")} at={actionsAt} close={() => setActionsAt(null)}
      actions={threadActions(view, channel, current, { defaultMinutes: room?.settings.timeoutMinutes ?? 20, turnLimit })} />}
  </>;
}

/** The header of an open channel: its members' faces, its threads and who answers. */
export function RoomHeader({ view }: { view: CrewView }) {
  const t = useT();
  const channel = view.channel;
  const feed = useFeed(channel?.id);
  const thread = openThread(view);
  // Opening a thread reads it.
  useEffect(() => { if (channel && thread) void roomsApi.markRead(channel.id, thread).catch(() => {}); }, [channel?.id, thread, view.turns.length]);
  if (!channel) return null;
  const members = channelMembers(channel, view.roster.bots);
  const value = channel.responder === "lead" ? `lead:${channel.leadId}` : channel.responder;
  const dm = isDm(channel);
  return <span className="flex min-w-0 items-center gap-2">
    <Faces members={members} channel={channel} view={view} />
    <FindToggle conversationId={thread} />
    {dm ? <span className="truncate text-xs text-muted">{t("teams.rooms.talking", { names: new Intl.ListFormat(currentLocale(), { type: "conjunction" }).format(members.map((bot) => bot.name)) })}</span> : <>
      {!feed && <ThreadPicker view={view} channel={channel} />}
      <button type="button" className="crew-room-select crew-room-picker" aria-pressed={feed} onClick={() => { setFeed(channel.id, !feed); void view.refresh().catch(() => {}); }}
        title={feed ? t("teams.rooms.backToConversation") : t("teams.rooms.showThreads")}>
        {feed ? <MessageSquare size={13} /> : <ListTree size={13} />}<span>{feed ? t("teams.rooms.conversation") : t("teams.rooms.threads")}</span>
      </button>
      <select className="crew-room-select" aria-label={t("teams.rooms.whoResponds")} value={value} title={t("teams.rooms.whoRespondsHint")}
        onChange={(event) => {
          const [kind, id] = event.target.value.split(":") as [CrewResponder | "lead", string | undefined];
          void saveResponder(view, channel, kind, kind === "lead" ? id : undefined);
        }}>
        <optgroup label={t("crew.profile.lead")}>{members.map((bot) => <option key={bot.id} value={`lead:${bot.id}`}>{t("teams.rooms.responder.lead", { name: bot.name })}</option>)}</optgroup>
        <optgroup label={t("teams.rooms.everyoneInChannel")}>
          {responderOptions.filter((option) => option.value !== "lead").map((option) => <option key={option.value} value={option.value}>{option.label("")}</option>)}
        </optgroup>
      </select>
    </>}
  </span>;
}
