import { useCallback, useState, type FormEvent } from "react";
import { History, Pencil, Pin, PinOff, X } from "lucide-react";
import type { CrewChannel } from "../../../../shared.js";
import type { MemoryEntry, TeamOverview } from "../../../../main/crew-features/memory.js";
import { dayLabel, memoryApi, problemOf, useMemoryChanged, when, type MemoryOwner } from "./api.js";
import { WaitingProposals } from "./Proposals.js";
import { MemoryJournal } from "./MemoryJournal.js";

const number = new Intl.NumberFormat();
const KIND = { person: "Person", place: "Place", decision: "Decision", term: "Term" } as const;
const TEAM_FILES = { "MEMORY.md": "team memory", "archive.md": "the team archive" };

function TeamNote({ entry, owner, versions, act }: { entry: MemoryEntry; owner: MemoryOwner & { kind: "channel" }; versions: { text: string; at: string }[]; act: (action: () => Promise<unknown>) => Promise<void> }) {
  const [editing, setEditing] = useState<string | null>(null);
  const [history, setHistory] = useState(false);
  async function save() {
    if (editing === null) return;
    if (editing.trim() && editing.trim() !== entry.text) await act(() => memoryApi.edit(owner, "MEMORY.md", entry.line, { text: editing }));
    setEditing(null);
  }
  return <li className="memory-note" data-pinned={entry.pinned ? "" : undefined}>
    <div className="min-w-0 flex-1">
      {editing === null ? <p className="memory-note-text">{entry.text}</p>
        : <input className="memory-input w-full" autoFocus value={editing} aria-label="Edit note" maxLength={1000} onChange={(event) => setEditing(event.target.value)}
          onBlur={() => void save()} onKeyDown={(event) => {
            if (event.key === "Enter") { event.preventDefault(); void save(); }
            if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setEditing(null); }
          }} />}
      <p className="memory-meta">{entry.pinned ? "Pinned · " : ""}{entry.kind ? `${KIND[entry.kind]} · ` : ""}{dayLabel(entry.date)}{entry.by ? ` · ${entry.by === "you" ? "added by you" : `from ${entry.by}`}` : ""}</p>
    </div>
    <div className="memory-note-tools">
      <button type="button" className="memory-icon" aria-label={`${entry.pinned ? "Unpin" : "Pin"}: ${entry.text}`} title={entry.pinned ? "Unpin" : "Pin, so it loads first"}
        onClick={() => void act(() => memoryApi.edit(owner, "MEMORY.md", entry.line, { pinned: !entry.pinned }))}>{entry.pinned ? <PinOff size={13} /> : <Pin size={13} />}</button>
      {versions.length > 0 && <button type="button" className="memory-icon" aria-label={`Previous versions: ${entry.text}`} aria-expanded={history} title="Previous versions" onClick={() => setHistory(!history)}><History size={13} /></button>}
      <button type="button" className="memory-icon" aria-label={`Edit: ${entry.text}`} title="Edit" onClick={() => setEditing(entry.text)}><Pencil size={13} /></button>
      <button type="button" className="memory-icon" aria-label={`Forget: ${entry.text}`} title="Forget" onClick={() => void act(() => memoryApi.forget(owner, "MEMORY.md", entry.line))}><X size={13} /></button>
    </div>
    {history && <div className="memory-versions" aria-label="Previous versions">
        {versions.map((version) => <div key={version.at} className="memory-version">
          <div className="min-w-0 flex-1"><p className="memory-note-text">{version.text}</p><p className="memory-meta">{when(version.at)}</p></div>
          <button type="button" className="memory-link" onClick={() => void act(() => memoryApi.restoreVersion(owner.id, entry.line, version.text)).then(() => setHistory(false))}>Restore</button>
        </div>)}
      </div>}
  </li>;
}

/** A channel's team memory: facts every member reads, pinned ones first. */
export function TeamMemoryTab({ channel }: { channel: CrewChannel }) {
  const owner = { kind: "channel" as const, id: channel.id };
  const [data, setData] = useState<TeamOverview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const load = useCallback(() => void memoryApi.team(channel.id).then(setData, (error) => setProblem(problemOf(error))), [channel.id]);
  useMemoryChanged(owner, load);
  const act = async (action: () => Promise<unknown>) => {
    setProblem(null);
    try { await action(); } catch (error) { setProblem(problemOf(error)); } finally { load(); }
  };
  function add(event: FormEvent) {
    event.preventDefault();
    if (note.trim()) void act(async () => { await memoryApi.add(owner, note); setNote(""); });
  }
  if (!data) return problem ? <p role="alert" className="memory-problem">{problem}</p> : <p className="memory-empty">Loading team memory...</p>;
  const { capacity } = data;
  return <div className="memory-tab">
    <section aria-label="Team memory">
      <h3>Team memory</h3>
      <form onSubmit={add} className="memory-add">
        <input className="memory-input" value={note} onChange={(event) => setNote(event.target.value)} placeholder="Something the team should know" aria-label="New team note" maxLength={1000} />
        <button type="submit" className="button memory-small" disabled={!note.trim()}>Add</button>
      </form>
      {problem && <p role="alert" className="memory-problem">{problem}</p>}
      {data.entries.length ? <ul className="memory-notes" aria-label="Team notes">
        {data.entries.map((entry) => <TeamNote key={entry.line} entry={entry} owner={owner} versions={data.versions[entry.line] ?? []} act={act} />)}
      </ul> : <p className="memory-empty">Nothing shared yet. Facts saved here load for every bot in {channel.name}.</p>}
      {data.entries.length > 0 && <p className={capacity.cutLines ? "memory-problem" : "memory-meta"}>
        {capacity.cutLines ? `${capacity.loadedLines} of ${capacity.lines} notes load; pin the essential ones.` : (capacity.lines === 1 ? "It loads for every member" : `All ${capacity.lines} load for every member`)} · {number.format(capacity.chars)} / {number.format(capacity.maxChars)} characters
      </p>}
    </section>
    <WaitingProposals filter={{ target: "team", channelId: channel.id }} />
    <section aria-label="Changes">
      <h3>Changes</h3>
      <MemoryJournal owner={owner} threads={TEAM_FILES} />
    </section>
  </div>;
}
