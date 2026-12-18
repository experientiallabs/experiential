import { useEffect, useRef, useState, useSyncExternalStore, type DragEvent, type FormEvent, type MouseEvent } from "react";
import { createPortal } from "react-dom";
import { ArrowLeft, Mic, MoreHorizontal, Square, Upload } from "lucide-react";
import type { MeetingsSnapshot } from "../../../../main/crew-features/meetings.js";
import type { MeetingEntry } from "../../../../main/crew-features/meetings-store.js";
import { Markdown } from "../../../components/Markdown.js";
import { ChatMenu, type MenuAction } from "../../ChatMenu.js";
import type { CrewView } from "../../slots/types.js";
import { recorder, END_TEXT } from "./recorder.js";
import { useT } from "../../locales/use-locale.js";
import { AUDIO_EXTENSIONS, AUDIO_MAX_BYTES, clock, meetingsApi, meetingsPage, message, shortDate, useMeetings, useMeetingsPage } from "./state.js";

/** One transcript line: `[1:05] Speaker 2: text`. A speaker counts only if the note lists it. */
export function parseLine(line: string, speakers: readonly string[]): { at: string; speaker?: string; text: string } {
  const match = /^\[(\d+:\d{2}(?::\d{2})?)\] (.*)$/.exec(line);
  if (!match) return { at: "", text: line };
  const rest = match[2]!;
  const speaker = speakers.find((name) => rest.startsWith(`${name}: `));
  return speaker ? { at: match[1]!, speaker, text: rest.slice(speaker.length + 2) } : { at: match[1]!, text: rest };
}

function RecordControl({ compact = false }: { compact?: boolean }) {
  const state = useSyncExternalStore(recorder.subscribe, recorder.get);
  const t = useT();
  if (state.phase === "recording") {
    return <span className="meetings-live" role="status" aria-label={t("voice.meetings.recordingAt", { time: clock(state.elapsedMs) })}>
      <span className="meetings-live-dot" aria-hidden="true" style={{ opacity: 0.45 + state.level * 0.55 }} />
      <span className="meetings-live-time">{clock(state.elapsedMs)}</span>
      <button type="button" className="button" onClick={() => void recorder.stop("stopped")}><Square size={12} aria-hidden="true" />{t("voice.common.stop")}</button>
    </span>;
  }
  if (state.phase === "saving") return <span className="meetings-live" role="status">{t("voice.common.transcribing")}</span>;
  return <button type="button" className="button" disabled={state.phase === "starting"} onClick={() => void recorder.start()}>
    <Mic size={14} aria-hidden="true" />{compact ? t("voice.meetings.record") : state.phase === "starting" ? t("voice.meetings.starting") : t("voice.meetings.record")}
  </button>;
}

function NotesList({ snapshot, selected, choose }: { snapshot: MeetingsSnapshot; selected: string | null; choose(id: string): void }) {
  const t = useT();
  return <ul className="meetings-list" aria-label={t("voice.meetings.title")}>
    {snapshot.pending.map((pending) => <li key={pending.id}><div className="meetings-list-row" aria-busy="true">
      <strong>{pending.title}</strong><span>{t("voice.common.transcribing")}</span>
    </div></li>)}
    {snapshot.notes.map((note) => <li key={note.id}>
      <button type="button" className="meetings-list-row" aria-current={note.id === selected ? "true" : undefined} onClick={() => choose(note.id)}>
        <strong>{note.title}</strong>
        <span>{snapshot.summarizing[note.id] ? t("voice.meetings.writerWriting", { name: snapshot.summarizing[note.id]!.name }) : `${shortDate(note.date)} · ${clock(note.durationMs)}${note.notes ? ` · ${t("voice.meetings.withNotes")}` : ""}`}</span>
      </button>
    </li>)}
  </ul>;
}

function NoteDetail({ entry, snapshot, view, back, problem }: { entry: MeetingEntry; snapshot: MeetingsSnapshot; view: CrewView; back(): void; problem(text: string | null): void }) {
  const [body, setBody] = useState<{ notes: string; transcript: string } | null>(null);
  const [menu, setMenu] = useState<{ kind: "summarize" | "more"; at: { x: number; y: number } } | null>(null);
  const [renaming, setRenaming] = useState(false);
  const titleInput = useRef<HTMLInputElement>(null);
  const writer = snapshot.summarizing[entry.id];
  const t = useT();
  useEffect(() => {
    let live = true;
    void meetingsApi.read(entry.id).then((read) => { if (live) setBody({ notes: read.notes, transcript: read.transcript }); }, (error) => problem(message(error)));
    return () => { live = false; };
  }, [entry.id, entry.notes?.at, entry.title, problem]);
  useEffect(() => { if (renaming) titleInput.current?.select(); }, [renaming]);
  const act = (work: () => Promise<unknown>) => void work().then(() => problem(null), (error) => problem(message(error)));
  const openMenu = (kind: "summarize" | "more") => (event: MouseEvent<HTMLButtonElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    setMenu({ kind, at: { x: box.left, y: box.bottom + 4 } });
  };
  const summarizeActions: MenuAction[] = [
    ...view.roster.bots.filter((bot) => !bot.hidden).map((bot) => ({ id: `bot-${bot.id}`, label: bot.name, run: () => act(() => meetingsApi.summarize(entry.id, { kind: "bot", id: bot.id })) })),
    ...view.roster.channels.map((channel, index) => ({ id: `channel-${channel.id}`, label: `# ${channel.name}`, separated: index === 0 && view.roster.bots.length > 0,
      run: () => act(() => meetingsApi.summarize(entry.id, { kind: "channel", id: channel.id })) })),
  ];
  const moreActions: MenuAction[] = [
    { id: "rename", label: t("voice.common.rename"), run: () => setRenaming(true) },
    { id: "reveal", label: t("voice.common.showInFolder"), run: () => act(() => meetingsApi.reveal(entry.id)) },
    { id: "delete", label: t("voice.common.delete"), danger: true, separated: true, run: () => act(async () => { if (await meetingsApi.remove(entry.id)) meetingsPage.select(null); }) },
  ];
  function rename(event: FormEvent) {
    event.preventDefault();
    const title = titleInput.current?.value ?? "";
    setRenaming(false);
    if (title.trim() && title.trim() !== entry.title) act(() => meetingsApi.rename(entry.id, title));
  }
  const facts = [shortDate(entry.date), clock(entry.durationMs), entry.speakers.length ? entry.speakers.join(", ") : null, entry.model].filter(Boolean).join(" · ");
  return <article className="meetings-detail" aria-label={entry.title}>
    <header className="meetings-detail-head">
      <button type="button" className="icon-button meetings-detail-back" aria-label={t("voice.meetings.allNotes")} onClick={back}><ArrowLeft size={15} /></button>
      <div className="min-w-0 flex-1">
        {renaming
          ? <form onSubmit={rename}><input ref={titleInput} className="meetings-title-input" aria-label={t("voice.meetings.noteTitle")} defaultValue={entry.title} maxLength={120}
              onBlur={rename} onKeyDown={(event) => { if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setRenaming(false); } }} /></form>
          : <h2 className="meetings-detail-title">{entry.title}</h2>}
        <p className="meetings-meta">{facts}</p>
      </div>
      <button type="button" className="button" aria-haspopup="menu" disabled={!summarizeActions.length || Boolean(writer)} onClick={openMenu("summarize")}>
        {writer ? t("voice.meetings.writerShort", { name: writer.name }) : entry.notes ? t("voice.meetings.rewrite") : t("voice.meetings.summarize")}
      </button>
      <button type="button" className="icon-button" aria-label={t("voice.meetings.actions")} aria-haspopup="menu" onClick={openMenu("more")}><MoreHorizontal size={15} /></button>
    </header>
    <div className="meetings-detail-body">
      {writer && <p className="meetings-status" role="status">{t("voice.meetings.writing")}</p>}
      {body?.notes && <section className="meetings-notes" aria-label={t("voice.meetings.notes")}><Markdown content={body.notes} /></section>}
      <section aria-label={t("voice.media.transcript")}>
        <h3 className="meetings-section-title">{t("voice.media.transcript")}</h3>
        {!body ? <p className="meetings-meta">{t("voice.common.loading")}</p>
          : body.transcript ? <ol className="meetings-transcript">
            {body.transcript.split("\n").map((line, index) => {
              const parsed = parseLine(line, entry.speakers);
              return <li key={index}><time>{parsed.at}</time><p>{parsed.speaker && <strong>{parsed.speaker}</strong>}{parsed.text}</p></li>;
            })}
          </ol>
          : <p className="meetings-meta">{t("voice.meetings.noSpeech")}</p>}
      </section>
    </div>
    {menu && <ChatMenu label={menu.kind === "summarize" ? t("voice.meetings.summarizeMenu") : t("voice.meetings.actions")} at={menu.at}
      actions={menu.kind === "summarize" ? summarizeActions : moreActions} close={() => setMenu(null)} />}
  </article>;
}

/** The Meeting notes page: over the chat area, with its own header and "Back to chat". */
export function MeetingsPage({ view }: { view: CrewView }) {
  const page = useMeetingsPage();
  const { snapshot, problem: loadProblem } = useMeetings();
  const [problem, setProblem] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const live = useSyncExternalStore(recorder.subscribe, recorder.get);
  const backButton = useRef<HTMLButtonElement>(null);
  const t = useT();
  const host = typeof document === "undefined" ? null : document.querySelector(".app-layout > main");
  useEffect(() => {
    if (!page.open) return;
    backButton.current?.focus();
    const escape = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || document.querySelector(".crew-menu, .crew-chat-menu, dialog[open]")) return;
      event.preventDefault();
      meetingsPage.close();
    };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, [page.open]);
  useEffect(() => { if (live.problem) setProblem(null); }, [live.problem]);
  if (!page.open || !host) return null;
  const notes = snapshot?.notes ?? [];
  const selected = notes.find((note) => note.id === page.noteId) ?? null;
  const importAudio = () => void meetingsApi.importFiles().then((ids) => { setProblem(null); if (ids.length) meetingsPage.select(ids.at(-1)!); }, (error) => setProblem(message(error)));
  async function drop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    const files = [...event.dataTransfer.files];
    if (!files.length) return;
    try {
      for (const file of files) {
        const extension = file.name.split(".").pop()?.toLowerCase() ?? "";
        if (!AUDIO_EXTENSIONS.includes(extension)) throw new Error(t("voice.meetings.notAudio", { name: file.name }));
        if (file.size > AUDIO_MAX_BYTES) throw new Error(t("voice.meetings.tooLarge", { name: file.name }));
        const id = await meetingsApi.importBytes(file.name, new Uint8Array(await file.arrayBuffer()));
        meetingsPage.select(id);
      }
      setProblem(null);
    } catch (error) { setProblem(message(error)); }
  }
  const shownProblem = problem ?? live.problem ?? loadProblem;
  return createPortal(<section className="meetings-page" aria-label={t("voice.meetings.title")} data-detail={selected ? "" : undefined}
    onDragOver={(event) => { if ([...event.dataTransfer.types].includes("Files")) { event.preventDefault(); setDragging(true); } }}
    onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false); }}
    onDrop={(event) => void drop(event)}>
    <header className="meetings-page-head">
      <button ref={backButton} type="button" className="button meetings-back" onClick={() => meetingsPage.close()}><ArrowLeft size={14} aria-hidden="true" />{t("voice.meetings.back")}</button>
      <h1 className="meetings-page-title">{t("voice.meetings.title")}</h1>
      <span className="ml-auto flex items-center gap-2">
        <button type="button" className="button" onClick={importAudio}><Upload size={14} aria-hidden="true" />{t("voice.meetings.import")}</button>
        <RecordControl />
      </span>
    </header>
    {live.phase === "recording" && <p className="meetings-hint">{t("voice.meetings.recordingHint")}</p>}
    {shownProblem && <div role="alert" className="meetings-problem"><span>{shownProblem}</span>
      {live.canRetry && !problem && <button type="button" onClick={() => void recorder.retry()}>{t("voice.meetings.tryAgain")}</button>}
      <button type="button" onClick={() => { setProblem(null); recorder.dismiss(); }}>{t("voice.meetings.dismiss")}</button></div>}
    {!shownProblem && live.ended && <p className="meetings-hint" role="status">{t(END_TEXT[live.ended.reason])}</p>}
    <div className="meetings-body">
      {!snapshot ? <p className="meetings-empty">{t("voice.common.loading")}</p>
        : !notes.length && !snapshot.pending.length ? <div className="meetings-empty">
          <p className="meetings-empty-title">{t("voice.meetings.empty")}</p>
          <p>{t("voice.meetings.emptyHint")}</p>
        </div>
        : <>
          <NotesList snapshot={snapshot} selected={selected?.id ?? null} choose={(id) => meetingsPage.select(id)} />
          {selected ? <NoteDetail key={selected.id} entry={selected} snapshot={snapshot} view={view} back={() => meetingsPage.select(null)} problem={setProblem} />
            : <div className="meetings-detail meetings-empty"><p>{t("voice.meetings.choose")}</p></div>}
        </>}
    </div>
    {dragging && <div className="meetings-drop" aria-hidden="true">{t("voice.meetings.drop")}</div>}
  </section>, host);
}
