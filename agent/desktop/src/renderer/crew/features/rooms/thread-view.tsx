import { ArrowLeft, MoreHorizontal } from "lucide-react";
import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import type { CrewChannel, Turn } from "../../../../shared.js";
import { mergeTurns } from "../../../events.js";
import { ChatComposer } from "../../../components/ChatComposer.js";
import { ChatMenu } from "../../ChatMenu.js";
import { CrewTurn } from "../../CrewThread.js";
import type { CrewView } from "../../slots/types.js";
import { CrewViewContext } from "../../view.js";
import { MentionMenu } from "./composer.js";
import { threadName } from "./model.js";
import { roomRows } from "./transcript.js";
import { reloadChannel, roomsApi, useRoomState, useThreads } from "./store.js";
import { change, threadActions } from "./thread-actions.js";

const time = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
const problem = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** A thread's turns, read once and kept current from live run events. */
function useTurns(conversationId: string): Turn[] {
  const [turns, setTurns] = useState<Turn[]>([]);
  useEffect(() => {
    let current = true;
    setTurns([]);
    void window.desktop.history(conversationId).then((history) => { if (current) setTurns((cached) => mergeTurns(cached, history)); }, () => {});
    const stop = window.desktop.onEvent((event) => {
      if (event.type === "events" && event.conversationId === conversationId) setTurns((cached) => mergeTurns(cached, [{ id: event.runId, index: event.index, events: event.events }]));
    });
    return () => { current = false; stop(); };
  }, [conversationId]);
  return turns;
}

/** Inline title: Enter or leaving the field saves (at most 80 characters), Escape keeps the old one. */
export function TitleField({ initial, save, done }: { initial: string; save: (title: string) => void; done: () => void }) {
  const [value, setValue] = useState(initial);
  const finished = useRef(false);
  const finish = (keep: boolean) => { if (finished.current) return; finished.current = true; if (!keep && value.trim() && value.trim() !== initial) save(value.trim()); done(); };
  return <input className="crew-thread-title-field" aria-label="Thread title" autoFocus maxLength={80} value={value} onChange={(event) => setValue(event.target.value)}
    onBlur={() => finish(false)} onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); finish(false); } if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); finish(true); } }} />;
}

/** One thread of a channel beside (or in place of) the feed: its heading and menu, its transcript and a reply box. */
export function ThreadView({ view, channel, conversationId, back }: { view: CrewView; channel: CrewChannel; conversationId: string; back?: () => void }) {
  const room = useRoomState(channel.id, conversationId);
  const threads = useThreads(channel.id);
  const summary = Array.isArray(threads) ? threads.find((entry) => entry.conversationId === conversationId) : undefined;
  const thread = room?.thread ?? summary;
  const turns = useTurns(conversationId);
  const [speakers, setSpeakers] = useState<Record<string, string>>({});
  const [renaming, setRenaming] = useState(false);
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const [draft, setDraft] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const running = view.state.active.some((run) => run.conversationId === conversationId);
  // The thread's own view: decorations and rows read the thread, not the channel's open conversation.
  const local: CrewView = useMemo(() => ({ ...view, selected: { kind: "channel", id: channel.id, thread: conversationId }, conversationId, turns }), [view, channel.id, conversationId, turns]);
  useEffect(() => { void window.desktop.crew.speakers(channel.id).then(setSpeakers, () => {}); }, [channel.id, turns.length, running]);
  useEffect(() => { void roomsApi.markRead(channel.id, conversationId).then(() => reloadChannel(channel.id), () => {}); }, [channel.id, conversationId, turns.length]);
  useEffect(() => { bottom.current?.scrollIntoView({ block: "end" }); }, [turns]);
  const bots = view.roster.bots;
  const closer = thread?.closedBy === "user" ? "you" : bots.find((bot) => bot.id === thread?.closedBy)?.name ?? "a bot";
  const rows = roomRows(local);
  const items: (Turn | { key: string; at: number; node: ReactNode })[] = [...turns, ...rows].sort((a, b) => ("key" in a ? a.at : a.events[0]?.ts ?? 0) - ("key" in b ? b.at : b.events[0]?.ts ?? 0));
  async function send() {
    const text = draft;
    if (!text.trim()) return;
    setDraft("");
    try { await window.desktop.crew.send({ kind: "channel", id: channel.id, thread: conversationId }, text); reloadChannel(channel.id); }
    catch (error) { setDraft((current) => current || text); view.report(problem(error)); }
  }
  const title = thread ? threadName({ ...thread, ...(summary ? { firstLine: summary.firstLine } : {}), main: conversationId === channel.conversationId }) : "Thread";
  return <CrewViewContext.Provider value={local}>
    <section className="crew-thread-panel" aria-label={`Thread: ${title}`}>
      <header className="crew-thread-head">
        {back && <button type="button" className="crew-room-link flex items-center gap-1" onClick={back}><ArrowLeft size={13} />Back to {channel.name}</button>}
        <div className="flex min-w-0 items-center gap-2">
          {renaming ? <TitleField initial={thread?.title ?? ""} done={() => setRenaming(false)} save={(next) => void change(view, channel, () => roomsApi.updateThread(channel.id, conversationId, { title: next }))} />
            : <button type="button" className="crew-thread-title" title="Rename" onClick={() => setRenaming(true)}>{title}</button>}
          {thread && <button type="button" className="icon-button ml-auto" aria-label="Thread actions" aria-haspopup="menu"
            onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMenu({ x: box.right - 200, y: box.bottom + 4 }); }}><MoreHorizontal size={15} /></button>}
        </div>
        {thread?.closedAt && <p className="crew-room-line">Closed by {closer} · {time.format(thread.closedAt)}
          <button type="button" className="crew-room-link" onClick={() => void change(view, channel, () => roomsApi.updateThread(channel.id, conversationId, { closed: false }))}>Reopen</button></p>}
      </header>
      <div className="crew-thread-body">
        {items.map((item) => "key" in item ? <Fragment key={item.key}>{item.node}</Fragment>
          : <CrewTurn key={item.id} turn={item} speaker={bots.find((bot) => bot.id === speakers[item.id]) ?? bots.find((bot) => bot.id === channel.leadId)} bots={bots}
            running={view.state.active.some((run) => run.runId === item.id)} answer={setDraft} />)}
        {!items.length && <p className="text-sm text-muted">No messages yet.</p>}
        <div ref={bottom} />
      </div>
      <div className="crew-thread-reply">
        <MentionMenu chat={{ kind: "channel", id: channel.id, thread: conversationId }} view={local} input={input} value={draft} setValue={setDraft} />
        <ChatComposer inputRef={input} value={draft} onChange={setDraft} onSubmit={() => void send()} running={running} rows={2} size="compact"
          onStop={() => void window.desktop.stop(conversationId).catch((error) => view.report(problem(error)))}
          sendDisabled={!draft.trim() || !view.state.connected} placeholder="Reply in this thread · @ to bring a bot in" ariaLabel="Reply in thread" testId="thread-composer" />
      </div>
      {menu && thread && <ChatMenu label="Thread actions" at={menu} close={() => setMenu(null)}
        actions={threadActions(view, channel, { ...thread, main: conversationId === channel.conversationId }, { rename: () => setRenaming(true), defaultMinutes: room?.settings.timeoutMinutes ?? 20 })} />}
    </section>
  </CrewViewContext.Provider>;
}
