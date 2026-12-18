import { ArrowLeft, MoreHorizontal } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { CrewChannel, Turn } from "../../../../shared.js";
import { mergeTurns } from "../../../events.js";
import { ChatMenu } from "../../ChatMenu.js";
import { CrewChat } from "../../chat/CrewChat.js";
import type { ComposerHandle } from "../../composer/CrewComposer.js";
import type { CrewView } from "../../slots/types.js";
import { CrewViewContext } from "../../view.js";
import { threadName } from "./model.js";
import { reloadChannel, roomsApi, useRoomState, useThreads } from "./store.js";
import { change, threadActions, useTurnLimit } from "./thread-actions.js";
import { useT } from "../../locales/use-locale.js";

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
  const t = useT();
  const [value, setValue] = useState(initial);
  const finished = useRef(false);
  const finish = (keep: boolean) => { if (finished.current) return; finished.current = true; if (!keep && value.trim() && value.trim() !== initial) save(value.trim()); done(); };
  return <input className="crew-thread-title-field" aria-label={t("teams.thread.titleLabel")} autoFocus maxLength={80} value={value} onChange={(event) => setValue(event.target.value)}
    onBlur={() => finish(false)} onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); finish(false); } if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); finish(true); } }} />;
}

/** One thread of a channel beside (or in place of) the feed: its heading and menu, its transcript and a reply box. */
export function ThreadView({ view, channel, conversationId, back }: { view: CrewView; channel: CrewChannel; conversationId: string; back?: () => void }) {
  const t = useT();
  const room = useRoomState(channel.id, conversationId);
  const turnLimit = useTurnLimit();
  const threads = useThreads(channel.id);
  const summary = Array.isArray(threads) ? threads.find((entry) => entry.conversationId === conversationId) : undefined;
  const thread = room?.thread ?? summary;
  const turns = useTurns(conversationId);
  const [speakers, setSpeakers] = useState<Record<string, string>>({});
  const [renaming, setRenaming] = useState(false);
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const composer = useRef<ComposerHandle>(null);
  const running = view.state.active.some((run) => run.conversationId === conversationId);
  // The thread's own view: decorations and rows read the thread, not the channel's open conversation.
  const local: CrewView = useMemo(() => ({ ...view, selected: { kind: "channel", id: channel.id, thread: conversationId }, conversationId, turns }), [view, channel.id, conversationId, turns]);
  useEffect(() => { void window.desktop.crew.speakers(channel.id).then(setSpeakers, () => {}); }, [channel.id, turns.length, running]);
  useEffect(() => { void roomsApi.markRead(channel.id, conversationId).then(() => reloadChannel(channel.id), () => {}); }, [channel.id, conversationId, turns.length]);
  const bots = view.roster.bots;
  const closer = thread?.closedBy === "user" ? null : bots.find((bot) => bot.id === thread?.closedBy)?.name ?? t("teams.problems.aBot");
  const title = thread ? threadName({ ...thread, ...(summary ? { firstLine: summary.firstLine } : {}), main: conversationId === channel.conversationId }) : t("teams.thread.thread");
  return <CrewViewContext.Provider value={local}>
    <section className="crew-thread-panel" aria-label={t("teams.thread.label", { name: title })}>
      <header className="crew-thread-head">
        {back && <button type="button" className="crew-room-link flex items-center gap-1" onClick={back}><ArrowLeft size={13} />{t("teams.handoff.backTo", { name: channel.name })}</button>}
        <div className="flex min-w-0 items-center gap-2">
          {renaming ? <TitleField initial={thread?.title ?? ""} done={() => setRenaming(false)} save={(next) => void change(view, channel, () => roomsApi.updateThread(channel.id, conversationId, { title: next }))} />
            : <button type="button" className="crew-thread-title" title={t("teams.dept.menu.rename")} onClick={() => setRenaming(true)}>{title}</button>}
          {thread && <button type="button" className="icon-button ml-auto" aria-label={t("teams.rooms.threadActions")} aria-haspopup="menu"
            onClick={(event) => { const box = event.currentTarget.getBoundingClientRect(); setMenu({ x: box.right - 200, y: box.bottom + 4 }); }}><MoreHorizontal size={15} /></button>}
        </div>
        {thread?.closedAt && <p className="crew-room-line">{closer === null ? t("teams.thread.closedByYou", { when: time.format(thread.closedAt) }) : t("teams.thread.closedBy", { name: closer, when: time.format(thread.closedAt) })}
          <button type="button" className="crew-room-link" onClick={() => void change(view, channel, () => roomsApi.updateThread(channel.id, conversationId, { closed: false }))}>{t("teams.thread.reopen")}</button></p>}
      </header>
      {/* The thread is a full chat: message actions, find, pins and the reply box with the channel's @ menu. */}
      <div className="crew-thread-chat">
        <CrewChat chat={local.selected!} conversationId={conversationId} turns={turns} lead={bots.find((bot) => bot.id === channel.leadId)}
          speakerOf={(runId) => bots.find((bot) => bot.id === speakers[runId]) ?? bots.find((bot) => bot.id === channel.leadId)}
          starting={false} signingIn={false} review={view.reviews.find((entry) => entry.conversationId === conversationId)} status=""
          openFile={() => {}} composerRef={composer} empty={<p className="text-sm text-muted">{t("teams.thread.empty")}</p>} />
      </div>
      {menu && thread && <ChatMenu label={t("teams.rooms.threadActions")} at={menu} close={() => setMenu(null)}
        actions={threadActions(view, channel, { ...thread, main: conversationId === channel.conversationId }, { rename: () => setRenaming(true), defaultMinutes: room?.settings.timeoutMinutes ?? 20, turnLimit })} />}
    </section>
  </CrewViewContext.Provider>;
}
