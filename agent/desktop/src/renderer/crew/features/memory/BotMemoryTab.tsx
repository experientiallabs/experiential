import { useCallback, useState, type FormEvent } from "react";
import { ChevronRight, FolderOpen, Trash2, X } from "lucide-react";
import type { CrewBot } from "../../../../shared.js";
import type { MemoryCapacity, MemoryOverview } from "../../../../main/crew-features/memory.js";
import { useCrewView } from "../../view.js";
import { t } from "../../locales/use-locale.js";
import { dayLabel, memoryApi, problemOf, useMemoryChanged, type MemoryOwner } from "./api.js";
import { MemoryEditor } from "./MemoryEditor.js";
import { MemoryJournal } from "./MemoryJournal.js";
import { InstructionHistory, UpkeepSection } from "./MemoryUpkeep.js";
import { WaitingProposals } from "./Proposals.js";

type Open = { path: string; title: string; readOnly?: boolean; placeholder: string };
const NOTES_SHOWN = 8;
const number = new Intl.NumberFormat();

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
  const over = capacity.cutLines > 0;
  return <div className="memory-gauge">
    <Bar label="Lines" value={capacity.lines} max={capacity.maxLines} over={over && capacity.lines > capacity.maxLines} />
    <Bar label="Size" value={capacity.chars} max={capacity.maxChars} over={over && capacity.chars > capacity.maxChars} />
    <p className="memory-meta">{number.format(capacity.lines)} / {capacity.maxLines} lines · {number.format(capacity.chars)} / {number.format(capacity.maxChars)} characters</p>
    {over && <p role="alert" className="memory-problem">{capacity.cutLines} {capacity.cutLines === 1 ? "line doesn't" : "lines don't"} load. Trim MEMORY.md or move notes into a topic.</p>}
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
  const view = useCrewView();
  const owner: MemoryOwner = { kind: "bot", id: bot.id };
  const [data, setData] = useState<MemoryOverview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [open, setOpen] = useState<Open | null>(null);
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
      setOpen({ path, title: `Topic ${path.slice(7, -3)}`, placeholder: "Write the note here." });
    });
  }

  if (open) return <MemoryEditor owner={owner} path={open.path} title={open.title} readOnly={open.readOnly} placeholder={open.placeholder} back={() => { setOpen(null); load(); }} />;
  if (!data) return problem ? <p role="alert" className="memory-problem">{problem}</p> : <p className="memory-empty">Loading memory...</p>;
  const notes = allNotes ? data.entries : data.entries.slice(0, NOTES_SHOWN);
  const threadLabels = Object.fromEntries(data.threads.map((thread) => [thread.path, thread.label]));
  const own = data.threads.find((thread) => thread.own);
  return <div className="memory-tab">
    <section aria-label="Memory setting" className="memory-setting">
      <label className="flex cursor-pointer items-center justify-between gap-3">
        <span className="text-[13px] font-medium">Let {bot.name} use memory</span>
        <input type="checkbox" role="switch" className="browser-access-switch" checked={data.enabled} disabled={busy}
          title={busy ? "Stop this bot's turn before changing this setting." : undefined}
          onChange={(event) => { const on = event.target.checked; setData({ ...data, enabled: on }); void act(() => memoryApi.setEnabled(bot.id, on)); }} />
      </label>
      <p className="memory-meta">{data.enabled ? "Notes load into every conversation. Plain files on this computer." : `Memory is off for ${bot.name}. Nothing loads; the files stay.`}</p>
    </section>
    {problem && <p role="alert" className="memory-problem">{problem}</p>}

    <section aria-label="Remembers">
      <h3>Remembers</h3>
      <form onSubmit={add} className="memory-add">
        <input className="memory-input" value={note} onChange={(event) => setNote(event.target.value)} placeholder="Something to remember" aria-label="New note" maxLength={1000} />
        <button type="submit" className="button memory-small" disabled={!note.trim()}>Add</button>
      </form>
      {data.entries.length ? <ul className="memory-notes" aria-label="Notes">
        {notes.map((entry) => <li key={entry.line} className="memory-note">
          <div className="min-w-0 flex-1">
            <p className="memory-note-text">{entry.text.replace(/ \(noticed\)$/, "")}</p>
            <p className="memory-meta">{dayLabel(entry.date)}{entry.until ? ` · until ${dayLabel(entry.until)}` : ""}{entry.text.endsWith(" (noticed)") ? " · noticed in a chat" : ""}{entry.by === "you" ? ` · ${t("memory.addedByYou")}` : ""}</p>
          </div>
          <button type="button" className="memory-icon" aria-label={`Forget: ${entry.text}`} title="Forget" onClick={() => void act(() => memoryApi.forget(owner, "MEMORY.md", entry.line))}><X size={13} /></button>
        </li>)}
      </ul> : <p className="memory-empty">Nothing remembered yet. {bot.name} saves lasting facts here, or add your own.</p>}
      {data.entries.length > NOTES_SHOWN && <button type="button" className="memory-link" onClick={() => setAllNotes(!allNotes)}>{allNotes ? "Show fewer" : `Show all ${data.entries.length}`}</button>}
      <div className="memory-actions">
        <button type="button" className="memory-link" onClick={() => setOpen({ path: "MEMORY.md", title: "MEMORY.md", placeholder: "Nothing remembered yet. Write one fact per line." })}>Edit as text</button>
        {data.other > 0 && <span className="memory-meta">{data.other} more {data.other === 1 ? "line" : "lines"} in the text</span>}
      </div>
    </section>

    <WaitingProposals filter={{ target: "about", botId: bot.id }} title="Waiting for you" />

    <section aria-label="Loads each turn">
      <h3>Loads each turn</h3>
      <MemoryGauge capacity={data.capacity} />
      {data.heavy && <p className="memory-meta">This bot loads a lot every turn. A tidy-up files detail into topics.</p>}
    </section>

    <UpkeepSection bot={bot} data={data} act={act} />

    <section aria-label="Topics">
      <h3>Topics</h3>
      <div className="memory-rows">
        {data.topics.map((file) => <Row key={file.path} title={file.name} open={() => setOpen({ path: file.path, title: `Topic ${file.name}`, placeholder: "Write the note here." })}
          remove={() => void act(() => memoryApi.deleteFile(owner, file.path))} removeLabel={`Delete topic ${file.name}`} />)}
      </div>
      <form onSubmit={newTopic} className="memory-add">
        <input className="memory-input" value={topic} onChange={(event) => setTopic(event.target.value)} placeholder="New topic, e.g. clients" aria-label="New topic name" maxLength={60} />
        <button type="submit" className="button memory-small" disabled={!topic.trim()}>Add</button>
      </form>
    </section>

    <section aria-label="Conversation notes">
      <h3>Conversation notes</h3>
      <div className="memory-rows">
        {!own && <Row title="This conversation" meta="Empty" open={() => setOpen({ path: `threads/${bot.conversationId}.md`, title: "Notes for this conversation", placeholder: "Nothing here yet. Write anything it should know in this chat only." })} />}
        {data.threads.map((thread) => <Row key={thread.path} title={thread.label}
          open={() => setOpen({ path: thread.path, title: thread.own ? "Notes for this conversation" : `Notes for ${thread.label}`, placeholder: "Nothing here yet. Write anything it should know in this chat only." })} />)}
      </div>
    </section>

    <section aria-label="Daily logs">
      <h3>Daily logs</h3>
      {data.logs.length ? <div className="memory-rows">
        {data.logs.slice(0, 7).map((file) => <Row key={file.path} title={dayLabel(file.name)} open={() => setOpen({ path: file.path, title: `Log, ${dayLabel(file.name)}`, readOnly: true, placeholder: "" })}
          remove={() => void act(() => memoryApi.deleteFile(owner, file.path))} removeLabel={`Delete the log of ${dayLabel(file.name)}`} />)}
      </div> : <p className="memory-empty">What {bot.name} did each day. Never loaded into chats.</p>}
    </section>

    <section aria-label="Changes">
      <h3>Changes</h3>
      <MemoryJournal owner={owner} threads={threadLabels} />
    </section>

    <InstructionHistory bot={bot} history={data.history} act={act} />

    <button type="button" className="memory-link memory-folder" onClick={() => void act(() => memoryApi.reveal(owner))}><FolderOpen size={13} />Show in folder</button>
  </div>;
}
