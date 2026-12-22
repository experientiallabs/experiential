import { useCallback, useEffect, useState, type FormEvent } from "react";
import { ChevronRight, FolderOpen, Trash2, X } from "lucide-react";
import type { CrewBot } from "../../../../shared.js";
import type { MemoryCapacity, MemoryOverview } from "../../../../main/crew-features/memory.js";
import { useCrewView } from "../../view.js";
import { t } from "../../locales/use-locale.js";
import { dayLabel, memoryApi, problemOf, takePendingNotes, useMemoryChanged, type MemoryOwner } from "./api.js";
import { MemoryEditor } from "./MemoryEditor.js";
import { MemoryJournal } from "./MemoryJournal.js";
import { InstructionHistory, UpkeepSection } from "./MemoryUpkeep.js";
import { WaitingProposals } from "./Proposals.js";
import { useT } from "../../locales/use-locale.js";
import { Button, Switch } from "../../../ui/index.js";
import { NoteText } from "./NoteText.js";
import { NotesPage } from "./NotesPage.js";

/** Whether an app here opens obsidian:// links; the link is offered only then. */
function useObsidian(): boolean {
  const [available, setAvailable] = useState(false);
  useEffect(() => { void memoryApi.obsidianAvailable().then(setAvailable, () => setAvailable(false)); }, []);
  return available;
}

type Open = { path: string; title: string; readOnly?: boolean; placeholder: string };
const NOTES_SHOWN = 8;

/** One bar of the load gauge: neutral until 80%, then stronger, and red once anything stops loading. */
function Bar({ label, value, max, over }: { label: string; value: number; max: number; over: boolean }) {
  const share = Math.min(1, value / max);
  const level = over ? "over" : share >= 0.8 ? "high" : "ok";
  return <div className="memory-bar-row">
    <span className="memory-bar-label">{label}</span>
    <span className="memory-bar" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={max} aria-valuenow={Math.min(value, max)} data-level={level}>
      <span style={{ width: `${share * 100}%` }} />
    </span>
  </div>;
}

export function MemoryGauge({ capacity }: { capacity: MemoryCapacity }) {
  const t = useT();
  const over = capacity.cutLines > 0;
  return <div className="memory-gauge">
    <Bar label={t("knowledge.memory.lines")} value={capacity.lines} max={capacity.maxLines} over={over && capacity.lines > capacity.maxLines} />
    <Bar label={t("knowledge.memory.size")} value={capacity.chars} max={capacity.maxChars} over={over && capacity.chars > capacity.maxChars} />
    <p className="memory-meta">{t("knowledge.memory.gauge", { lines: capacity.lines, maxLines: capacity.maxLines, chars: capacity.chars, maxChars: capacity.maxChars })}</p>
    {over && <p role="alert" className="memory-problem">{t("knowledge.memory.cut", { count: capacity.cutLines })}</p>}
  </div>;
}

function Row({ title, meta, open, remove, removeLabel }: { title: string; meta?: string; open: () => void; remove?: () => void; removeLabel?: string }) {
  return <div className="memory-row">
    <button type="button" className="memory-row-open" onClick={open}>
      <span className="min-w-0 flex-1 truncate">{title}</span>
      {meta && <span className="memory-meta shrink-0">{meta}</span>}
      <ChevronRight size={13} className="shrink-0 text-muted" />
    </button>
    {remove && <button type="button" className="memory-icon" aria-label={removeLabel} onClick={remove}><Trash2 size={13} /></button>}
  </div>;
}

/** A bot's memory: the switch, what it remembers, how much loads, topics, notes, logs and changes. */
export function BotMemoryTab({ bot }: { bot: CrewBot }) {
  const t = useT();
  const view = useCrewView();
  const owner: MemoryOwner = { kind: "bot", id: bot.id };
  const [data, setData] = useState<MemoryOverview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  // The chat menu's Memory opens straight on that conversation's notes.
  const [open, setOpen] = useState<Open | null>(() => {
    const path = takePendingNotes(bot.id);
    return path ? { path, title: t("knowledge.memory.notesHere"), placeholder: t("knowledge.memory.threadPlaceholder") } : null;
  });
  const [tidying, setTidying] = useState(false);
  const [page, setPage] = useState(false);
  const obsidian = useObsidian();
  const [note, setNote] = useState("");
  const [topic, setTopic] = useState("");
  const [allNotes, setAllNotes] = useState(false);
  const busy = view.activity({ kind: "bot", id: bot.id }).working;
  const load = useCallback(() => void memoryApi.overview(bot.id).then((next) => { setData(next); }, (error) => setProblem(problemOf(error))), [bot.id]);
  useMemoryChanged(owner, load);

  async function act(action: () => Promise<unknown>) {
    setProblem(null);
    try { await action(); } catch (error) { setProblem(problemOf(error)); } finally { load(); }
  }
  function add(event: FormEvent) {
    event.preventDefault();
    if (!note.trim()) return;
    void act(async () => { await memoryApi.add(owner, note); setNote(""); });
  }
  function newTopic(event: FormEvent) {
    event.preventDefault();
    if (!topic.trim()) return;
    void act(async () => {
      const path = await memoryApi.newTopic(bot.id, topic);
      setTopic("");
      setOpen({ path, title: t("knowledge.memory.topicTitle", { name: path.slice(7, -3) }), placeholder: t("knowledge.memory.writeNote") });
    });
  }

  if (page && data) return <NotesPage bot={bot} topics={data.topics} back={() => { setPage(false); load(); }} />;
  if (open) return <MemoryEditor owner={owner} path={open.path} title={open.title} readOnly={open.readOnly} placeholder={open.placeholder} back={() => { setOpen(null); load(); }} />;
  if (!data) return problem ? <p role="alert" className="memory-problem">{problem}</p> : <p className="memory-empty">{t("knowledge.memory.loading")}</p>;
  const notes = allNotes ? data.entries : data.entries.slice(0, NOTES_SHOWN);
  const threadLabels = Object.fromEntries(data.threads.map((thread) => [thread.path, thread.label]));
  const own = data.threads.find((thread) => thread.own);
  return <div className="memory-tab">
    <section aria-label={t("knowledge.memory.setting")} className="memory-setting">
      <label className="flex cursor-pointer items-center justify-between gap-3">
        <span className="text-[13px] font-medium">{t("knowledge.memory.letUse", { bot: bot.name })}</span>
        <Switch checked={data.enabled} disabled={busy}
          title={busy ? t("knowledge.memory.stopFirst") : undefined}
          onChange={(event) => { const on = event.target.checked; setData({ ...data, enabled: on }); void act(() => memoryApi.setEnabled(bot.id, on)); }} />
      </label>
      <p className="memory-meta">{data.enabled ? t("knowledge.memory.onDetail") : t("knowledge.memory.offDetail", { bot: bot.name })}</p>
    </section>
    {problem && <p role="alert" className="memory-problem">{problem}</p>}

    <section aria-label={t("knowledge.memory.remembers")}>
      <h3>{t("knowledge.memory.remembers")}</h3>
      <form onSubmit={add} className="memory-add">
        <input className="memory-input" value={note} onChange={(event) => setNote(event.target.value)} placeholder={t("knowledge.memory.somethingToRemember")} aria-label={t("knowledge.memory.newNote")} maxLength={1000} />
        <Button type="submit" size="sm" disabled={!note.trim()}>{t("knowledge.add")}</Button>
      </form>
      {data.entries.length ? <ul className="memory-notes" aria-label={t("knowledge.memory.notes")}>
        {notes.map((entry) => <li key={entry.line} className="memory-note">
          <div className="min-w-0 flex-1">
            <NoteText text={entry.text.replace(/ \(noticed\)$/, "")} />
            <p className="memory-meta">{[dayLabel(entry.date), entry.until ? t("knowledge.memory.until", { date: dayLabel(entry.until) }) : "", entry.text.endsWith(" (noticed)") ? t("knowledge.memory.noticedInChat") : "", entry.by === "you" ? t("memory.addedByYou") : ""].filter(Boolean).join(" · ")}</p>
          </div>
          <button type="button" className="memory-icon" aria-label={t("knowledge.memory.forgetEntry", { text: entry.text })} title={t("knowledge.memory.forget")} onClick={() => void act(() => memoryApi.forget(owner, "MEMORY.md", entry.line))}><X size={13} /></button>
        </li>)}
      </ul> : <p className="memory-empty">{t("knowledge.memory.botEmpty", { bot: bot.name })}</p>}
      {data.entries.length > NOTES_SHOWN && <button type="button" className="memory-link" onClick={() => setAllNotes(!allNotes)}>{allNotes ? t("knowledge.showFewer") : t("knowledge.showAll", { count: data.entries.length })}</button>}
      <div className="memory-actions">
        <button type="button" className="memory-link" onClick={() => setPage(true)}>{t("knowledge.memory.editAsText")}</button>
        {data.other > 0 && <span className="memory-meta">{t("knowledge.memory.moreLines", { count: data.other })}</span>}
      </div>
      {/* Said where the notes are, not only under Advanced: a heavy memory slows and costs every turn. */}
      {data.heavy && <div className="memory-heavy">
        <p className="memory-meta">{t("knowledge.memory.heavy")}</p>
        <Button size="sm" disabled={tidying} onClick={() => { setTidying(true); void act(() => memoryApi.tidy(bot.id)).finally(() => setTidying(false)); }}>
          {t(tidying ? "knowledge.memory.tidying" : "knowledge.memory.tidyMemory")}</Button>
      </div>}
    </section>

    <WaitingProposals filter={{ target: "about", botId: bot.id }} title={t("knowledge.memory.waiting")} />

    {/* What it loads, upkeep, topics, notes, logs and history: one disclosure, closed until asked for. */}
    <details className="tools-disclosure memory-advanced">
      <summary><ChevronRight size={14} aria-hidden="true" className="rtl:-scale-x-100" />{t("settings.advancedTag")}</summary>
    <section aria-label={t("knowledge.memory.loadsEachTurn")}>
      <h3>{t("knowledge.memory.loadsEachTurn")}</h3>
      <MemoryGauge capacity={data.capacity} />
    </section>

    <UpkeepSection bot={bot} data={data} act={act} />

    <section aria-label={t("knowledge.memory.topics")}>
      <h3>{t("knowledge.memory.topics")}</h3>
      <div className="memory-rows">
        {data.topics.map((file) => <Row key={file.path} title={file.name} open={() => setOpen({ path: file.path, title: t("knowledge.memory.topicTitle", { name: file.name }), placeholder: t("knowledge.memory.writeNote") })}
          remove={() => void act(() => memoryApi.deleteFile(owner, file.path))} removeLabel={t("knowledge.memory.deleteTopic", { name: file.name })} />)}
      </div>
      <form onSubmit={newTopic} className="memory-add">
        <input className="memory-input" value={topic} onChange={(event) => setTopic(event.target.value)} placeholder={t("knowledge.memory.newTopic")} aria-label={t("knowledge.memory.newTopicName")} maxLength={60} />
        <Button type="submit" size="sm" disabled={!topic.trim()}>{t("knowledge.add")}</Button>
      </form>
    </section>

    <section aria-label={t("knowledge.memory.conversationNotes")}>
      <h3>{t("knowledge.memory.conversationNotes")}</h3>
      <div className="memory-rows">
        {!own && <Row title={t("knowledge.memory.thisConversation")} meta={t("knowledge.memory.empty")} open={() => setOpen({ path: `threads/${bot.conversationId}.md`, title: t("knowledge.memory.notesHere"), placeholder: t("knowledge.memory.threadPlaceholder") })} />}
        {data.threads.map((thread) => <Row key={thread.path} title={thread.label}
          open={() => setOpen({ path: thread.path, title: thread.own ? t("knowledge.memory.notesHere") : t("knowledge.memory.notesFor", { name: thread.label }), placeholder: t("knowledge.memory.threadPlaceholder") })} />)}
      </div>
    </section>

    <section aria-label={t("knowledge.memory.dailyLogs")}>
      <h3>{t("knowledge.memory.dailyLogs")}</h3>
      {data.logs.length ? <div className="memory-rows">
        {data.logs.slice(0, 7).map((file) => <Row key={file.path} title={dayLabel(file.name)} open={() => setOpen({ path: file.path, title: t("knowledge.memory.logTitle", { date: dayLabel(file.name) }), placeholder: "" })}
          remove={() => void act(() => memoryApi.deleteFile(owner, file.path))} removeLabel={t("knowledge.memory.deleteLog", { date: dayLabel(file.name) })} />)}
      </div> : <p className="memory-empty">{t("knowledge.memory.logsEmpty", { bot: bot.name })}</p>}
    </section>

    <section aria-label={t("knowledge.memory.changes")}>
      <h3>{t("knowledge.memory.changes")}</h3>
      <MemoryJournal owner={owner} threads={threadLabels} />
    </section>

    <InstructionHistory bot={bot} history={data.history} act={act} />

    <div className="memory-actions">
      <button type="button" className="memory-link memory-folder" onClick={() => void act(() => memoryApi.reveal(owner))}><FolderOpen size={13} />{t("knowledge.memory.reveal")}</button>
      {obsidian && <button type="button" className="memory-link" onClick={() => void act(() => memoryApi.openObsidian(owner))}>{t("mem2.memory.openObsidian")}</button>}
    </div>
    </details>
  </div>;
}
