import { ArrowDown, ArrowUp, MoreHorizontal, Pin } from "lucide-react";
import { useEffect, useRef, useState, type RefObject } from "react";
import type { CrewChannel } from "../../../../shared.js";
import type { ThreadSummary } from "../../../../crew-rooms.js";
import { ChatComposer } from "../../../components/ChatComposer.js";
import { BotAvatar } from "../../Avatar.js";
import { Button, EmptyState, IconButton, Menu, Segmented, StatusDot, useMenu } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { MentionMenu } from "./composer.js";
import { closedLabel, feedItems, fitsBeside, repliesLabel, rowMark, whenLabel } from "./feed-model.js";
import { threadName } from "./model.js";
import { reloadChannel, reloadThreads, roomsApi, useRoomState, useThreads } from "./store.js";
import { change, openThreadOf, threadActions, useTurnLimit } from "./thread-actions.js";
import { ThreadView, TitleField } from "./thread-view.js";
import { useT } from "../../locales/use-locale.js";

/**
 * What is typed in a channel's "Start a thread" box, kept per channel outside the component: the feed can
 * mount again just after it opens (or after a thread view), and the person's words must survive that.
 */
const feedDrafts = new Map<string, string>();
function useFeedDraft(channelId: string): [string, (next: string | ((current: string) => string)) => void] {
  const [draft, setState] = useState(() => feedDrafts.get(channelId) ?? "");
  const setDraft = (next: string | ((current: string) => string)) => setState((current) => {
    const value = typeof next === "function" ? next(current) : next;
    if (value) feedDrafts.set(channelId, value); else feedDrafts.delete(channelId);
    return value;
  });
  return [draft, setDraft];
}

/** How long making a thread may take before the feed says it did not open (the text stays in the box). */
export const THREAD_CREATE_TIMEOUT_MS = 10_000;
class TimedOut extends Error {}
const withTimeout = <T,>(promise: Promise<T>, ms: number): Promise<T> => new Promise<T>((resolve, reject) => {
  const timer = setTimeout(() => reject(new TimedOut()), ms);
  promise.then((value) => { clearTimeout(timer); resolve(value); }, (error: unknown) => { clearTimeout(timer); reject(error); });
});

const problem = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

function FeedRow({ view, channel, thread, open, opened, defaultMinutes }: {
  view: CrewView; channel: CrewChannel; thread: ThreadSummary; open: boolean; opened: (id: string) => void; defaultMinutes: number;
}) {
  const t = useT();
  const menu = useMenu();
  const [renaming, setRenaming] = useState(false);
  const turnLimit = useTurnLimit();
  const bot = (id: string | undefined) => view.roster.bots.find((entry) => entry.id === id);
  const starter = thread.startedBy === "user" ? t("teams.memory.you") : bot(thread.startedBy)?.name ?? t("shell.someone");
  const mark = rowMark(thread);
  const working = bot(thread.working);
  const titled = !!thread.title && thread.title !== thread.firstLine;
  const first = thread.main && !thread.firstLine ? t("teams.feed.firstThread") : thread.firstLine || t("teams.feed.attachment");
  // One meta line: who started it and when, its replies, and what it is waiting on.
  const meta = [`${starter} · ${whenLabel(thread.createdAt)}`, ...thread.replies > 0 ? [repliesLabel(thread.replies)] : [],
    ...thread.closedAt ? [t("teams.problems.closed")] : [], ...thread.archivedAt ? [t("teams.feed.archived")] : []].join(" · ");
  return <div role="listitem" className="crew-feed-row" data-open={open ? "" : undefined} data-mark={mark ?? undefined}>
    {renaming ? <TitleField initial={thread.title} done={() => setRenaming(false)} save={(title) => void change(view, channel, () => roomsApi.updateThread(channel.id, thread.conversationId, { title }))} />
      : <button type="button" className="crew-feed-open" aria-current={open ? "true" : undefined} onClick={() => opened(thread.conversationId)}
        aria-label={mark === "waiting" ? t("teams.feed.rowWaiting", { name: threadName(thread) }) : mark === "unread" ? t("teams.feed.rowUnread", { name: threadName(thread) }) : threadName(thread)}>
        <span className="crew-feed-title">
          {mark && <span className="crew-feed-dot" data-mark={mark} aria-hidden="true" />}
          <span className="min-w-0 flex-1 truncate">{titled ? thread.title : first}</span>
          {thread.pinned && <Pin size={12} className="shrink-0 text-muted" aria-label={t("teams.feed.pinned")} />}
        </span>
        {titled && <span className="crew-feed-first">{first}</span>}
        {thread.last.map((reply, index) => <span key={index} className="crew-feed-reply">
          {bot(reply.botId) ? <BotAvatar bot={bot(reply.botId)!} size={20} /> : null}<span className="truncate">{reply.text}</span>
        </span>)}
        <span className="crew-feed-meta">
          <span className="min-w-0 truncate">{meta}</span>
          {mark === "waiting" && <StatusDot status="waiting">{t("teams.map.waitingForYou")}</StatusDot>}
          {working && <StatusDot status="working">{t("crew.app.isWorking", { name: working.name })}</StatusDot>}
        </span>
      </button>}
    <IconButton className="crew-feed-more" label={t("teams.board.cardActions", { title: threadName(thread) })} icon={<MoreHorizontal size={15} />} aria-haspopup="menu"
      aria-expanded={menu.anchor !== null} onClick={(event) => menu.toggle(event.currentTarget)} />
    {menu.anchor && <Menu label={t("teams.board.cardActions", { title: threadName(thread) })} anchor={menu.anchor} align="end" close={menu.close}
      entries={threadActions(view, channel, thread, { rename: () => setRenaming(true), opened, defaultMinutes, turnLimit })} />}
  </div>;
}

/** Finds unread or waiting rows scrolled out of view, above or below. */
function useOffscreenMarks(list: RefObject<HTMLDivElement | null>, deps: unknown[]): { above?: HTMLElement; below?: HTMLElement } {
  const [marks, setMarks] = useState<{ above?: HTMLElement; below?: HTMLElement }>({});
  useEffect(() => {
    const box = list.current;
    if (!box) return;
    const measure = () => {
      const frame = box.getBoundingClientRect();
      const rows = [...box.querySelectorAll<HTMLElement>(".crew-feed-row[data-mark]")];
      setMarks({ above: rows.findLast((row) => row.getBoundingClientRect().bottom < frame.top), below: rows.find((row) => row.getBoundingClientRect().top > frame.bottom) });
    };
    measure();
    box.addEventListener("scroll", measure);
    return () => box.removeEventListener("scroll", measure);
  }, deps);
  return marks;
}

/** A channel as a feed of its threads: every line sent here starts a thread, opened beside the feed when it fits. */
export function RoomFeed({ view }: { view: CrewView }) {
  const t = useT();
  const channel = view.channel!;
  const threads = useThreads(channel.id);
  const room = useRoomState(channel.id, channel.conversationId);
  // The open thread is also the window's selection, so the header (pin, find, export, call, limit) acts on it.
  const selectedThread = view.selected?.thread ?? null;
  const [open, setOpenState] = useState<string | null>(selectedThread);
  const setOpen = (conversationId: string | null) => { setOpenState(conversationId); openThreadOf(view, channel, conversationId ?? channel.conversationId); };
  useEffect(() => { if (selectedThread && selectedThread !== open) setOpenState(selectedThread); }, [selectedThread]);
  const [showArchived, setShowArchived] = useState(false);
  // "Pinned" shows only pinned threads; starting a thread clears it, so the new thread is in view.
  const [pinnedOnly, setPinnedOnly] = useState(false);
  const [folds, setFolds] = useState(false);
  const [draft, setDraft] = useFeedDraft(channel.id);
  const [width, setWidth] = useState(1200);
  const frame = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    if (!frame.current) return;
    const observer = new ResizeObserver(([entry]) => setWidth(entry!.contentRect.width));
    observer.observe(frame.current);
    return () => observer.disconnect();
  }, []);
  const loaded = Array.isArray(threads) ? threads : [];
  const pinned = loaded.filter((thread) => thread.pinned && (showArchived || !thread.archivedAt)).length;
  const items = feedItems(pinnedOnly ? loaded.filter((thread) => thread.pinned) : loaded, showArchived, folds);
  const marks = useOffscreenMarks(list, [loaded.length, threads === null, open]);
  const archived = loaded.filter((thread) => thread.archivedAt).length;
  const beside = fitsBeside(width);
  // A thread that could not start: why, in one line, and the thread its message is for when the thread itself opened.
  const [failed, setFailed] = useState<{ text: string; into?: string } | null>(null);
  /**
   * Starts a thread in two steps: make it (bounded: a create that does not come back in time says so) and
   * open it, then send the line into it through the channel's own send, whose queue and progress the open
   * thread shows. The typed text goes back into the box whenever a step fails; nothing fails silently.
   */
  async function start() {
    const text = draft;
    if (!text.trim()) return;
    const into = failed?.into;
    setDraft(""); setFailed(null);
    setPinnedOnly(false);
    let conversationId = into;
    if (!conversationId) {
      try { conversationId = (await withTimeout(roomsApi.newThread(channel.id), THREAD_CREATE_TIMEOUT_MS)).conversationId; }
      catch (error) {
        setDraft((current) => current || text);
        setFailed({ text: error instanceof TimedOut ? t("onboard.thread.slow") : problem(error) ? t("teams.feed.startFailedWith", { problem: problem(error) }) : t("teams.feed.startFailed") });
        return;
      }
      reloadThreads(channel.id);
      setOpen(conversationId);
    }
    try { await window.desktop.crew.send({ kind: "channel", id: channel.id, thread: conversationId }, text); reloadThreads(channel.id); }
    catch (error) {
      setDraft((current) => current || text);
      setFailed({ into: conversationId, text: problem(error) ? t("teams.feed.startFailedWith", { problem: problem(error) }) : t("teams.feed.startFailed") });
    }
  }
  const feed = <div className="crew-feed" style={beside && open ? { flexBasis: "max(420px, 45%)" } : undefined}>
    {(pinned > 0 || pinnedOnly) && <Segmented size="sm" className="crew-feed-filter" label={t("teams.feed.filter")} value={pinnedOnly ? "pinned" : "all"} onChange={(value) => setPinnedOnly(value === "pinned")}
      options={[{ value: "all", label: t("teams.feed.filterAll") }, { value: "pinned", label: t("teams.feed.filterPinned") }]} />}
    <div ref={list} className="crew-feed-list" role="list" aria-label={t("teams.feed.threadsIn", { name: channel.name })}>
      {threads === "failed" ? <EmptyState layout="page" action={<Button size="sm" onClick={() => reloadThreads(channel.id)}>{t("queue.retry")}</Button>}>{t("teams.feed.loadFailed")}</EmptyState>
        : threads === null ? <p className="crew-feed-empty text-muted">{t("teams.feed.loading")}</p>
        : !items.length ? <EmptyState layout="page">{pinnedOnly ? t("teams.feed.noPinned") : t("teams.feed.empty")}</EmptyState>
        : items.map((item) => item.kind === "thread"
          ? <FeedRow key={item.thread.conversationId} view={view} channel={channel} thread={item.thread} open={open === item.thread.conversationId} opened={setOpen} defaultMinutes={room?.settings.timeoutMinutes ?? 20} />
          : <button key={`fold-${item.threads[0]!.conversationId}`} type="button" className="crew-feed-fold" onClick={() => setFolds(true)}>{closedLabel(item.threads.length)}</button>)}
      {(archived > 0 || folds) && <div className="crew-feed-toggles">
        {archived > 0 && <button type="button" className="crew-room-link" onClick={() => setShowArchived(!showArchived)}>{showArchived ? t("teams.feed.hideArchived") : t("teams.feed.showArchived", { count: archived })}</button>}
        {folds && <button type="button" className="crew-room-link" onClick={() => setFolds(false)}>{t("teams.feed.foldClosed")}</button>}
      </div>}
    </div>
    {marks.above && <button type="button" className="crew-feed-jump" data-at="top" onClick={() => marks.above?.scrollIntoView({ block: "center" })}><ArrowUp size={12} />{t("teams.feed.unreadAbove")}</button>}
    {marks.below && <button type="button" className="crew-feed-jump" data-at="bottom" onClick={() => marks.below?.scrollIntoView({ block: "center" })}><ArrowDown size={12} />{t("teams.feed.unreadBelow")}</button>}
    <div className="crew-feed-composer">
      <MentionMenu chat={{ kind: "channel", id: channel.id }} view={view} input={input} value={draft} setValue={setDraft} />
      <ChatComposer inputRef={input} value={draft} onChange={setDraft} onSubmit={() => void start()} running={false} rows={1} size="compact"
        sendDisabled={!draft.trim() || !view.state.connected} placeholder={t("teams.feed.composer")} ariaLabel={t("teams.feed.startThread")} testId="feed-composer" />
      {failed && <p role="alert" className="crew-feed-problem">{failed.text}{" "}
        <button type="button" className="crew-room-link" disabled={!draft.trim()} onClick={() => void start()}>{t("classic.settings.servers.tryAgain")}</button></p>}
    </div>
  </div>;
  return <div ref={frame} className="crew-feed-frame">
    {open && !beside ? <ThreadView view={view} channel={channel} conversationId={open} back={() => { setOpen(null); reloadChannel(channel.id); }} />
      : <>{feed}{open && <ThreadView view={view} channel={channel} conversationId={open} />}</>}
  </div>;
}
