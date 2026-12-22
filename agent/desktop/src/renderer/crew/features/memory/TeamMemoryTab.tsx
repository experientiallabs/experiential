import { useCallback, useRef, useState, type FormEvent } from "react";
import { History, Pencil, Pin, PinOff, X } from "lucide-react";
import type { CrewChannel } from "../../../../shared.js";
import type { MemoryEntry, TeamOverview } from "../../../../main/crew-features/memory.js";
import { dayLabel, memoryApi, problemOf, useMemoryChanged, when, type MemoryOwner } from "./api.js";
import { WaitingProposals } from "./Proposals.js";
import { MemoryJournal } from "./MemoryJournal.js";
import { t as translate, useT } from "../../locales/use-locale.js";
import { Button } from "../../../ui/index.js";
import { NoteText } from "./NoteText.js";

const KIND = { person: "knowledge.memory.kind.person", place: "knowledge.memory.kind.place", decision: "knowledge.memory.kind.decision", term: "knowledge.memory.kind.term" } as const;
const teamFiles = () => ({ "MEMORY.md": translate("knowledge.memory.teamFile"), "archive.md": translate("knowledge.memory.teamArchive") });

function TeamNote({ entry, owner, versions, act }: { entry: MemoryEntry; owner: MemoryOwner & { kind: "channel" }; versions: { text: string; at: string }[]; act: (action: () => Promise<unknown>) => Promise<void> }) {
  const t = useT();
  const [editing, setEditing] = useState<string | null>(null);
  const [history, setHistory] = useState(false);
  /** The note as it read when editing started: a different line now means someone changed it meanwhile. */
  const [base, setBase] = useState<string | null>(null);
  const changed = editing !== null && base !== null && base !== entry.line;
  const start = (text: string) => { setBase(entry.line); setEditing(text); };
  async function save(keepMine = false) {
    if (editing === null || (changed && !keepMine)) return;
    if (editing.trim() && editing.trim() !== entry.text) await act(() => memoryApi.edit(owner, "MEMORY.md", entry.line, { text: editing }));
    setEditing(null); setBase(null);
  }
  return <li className="memory-note" data-pinned={entry.pinned ? "" : undefined}>
    <div className="min-w-0 flex-1">
      {editing === null ? <NoteText text={entry.text} />
        : <input className="memory-input w-full" autoFocus value={editing} aria-label={t("knowledge.memory.editNote")} maxLength={1000} onChange={(event) => setEditing(event.target.value)}
          onBlur={() => void save()} onKeyDown={(event) => {
            if (event.key === "Enter") { event.preventDefault(); void save(); }
            if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setEditing(null); setBase(null); }
          }} />}
      {changed && <div role="alert" className="memory-notice">
        <p>{t("knowledge.memory.noteChanged")}</p>
        <div className="flex gap-2">
          <Button size="sm" onMouseDown={(event) => event.preventDefault()} onClick={() => start(entry.text)}>{t("knowledge.memory.reloadLatest")}</Button>
          <Button size="sm" onMouseDown={(event) => event.preventDefault()} onClick={() => void save(true)}>{t("knowledge.memory.keepMine")}</Button>
        </div>
      </div>}
      <p className="memory-meta">{[entry.pinned ? t("knowledge.memory.pinned") : "", entry.kind ? t(KIND[entry.kind]) : "", dayLabel(entry.date),
        entry.by ? (entry.by === "you" ? t("knowledge.memory.addedByYou") : t("knowledge.memory.from", { name: entry.by })) : ""].filter(Boolean).join(" · ")}</p>
    </div>
    <div className="memory-note-tools">
      <button type="button" className="memory-icon" aria-label={t(entry.pinned ? "knowledge.memory.unpinEntry" : "knowledge.memory.pinEntry", { text: entry.text })} title={t(entry.pinned ? "knowledge.memory.unpin" : "knowledge.memory.pinHint")}
        onClick={() => void act(() => memoryApi.edit(owner, "MEMORY.md", entry.line, { pinned: !entry.pinned }))}>{entry.pinned ? <PinOff size={13} /> : <Pin size={13} />}</button>
      {versions.length > 0 && <button type="button" className="memory-icon" aria-label={t("knowledge.memory.versionsEntry", { text: entry.text })} aria-expanded={history} title={t("knowledge.memory.versions")} onClick={() => setHistory(!history)}><History size={13} /></button>}
      <button type="button" className="memory-icon" aria-label={t("knowledge.memory.editEntry", { text: entry.text })} title={t("common.edit")} onClick={() => start(entry.text)}><Pencil size={13} /></button>
      <button type="button" className="memory-icon" aria-label={t("knowledge.memory.forgetEntry", { text: entry.text })} title={t("knowledge.memory.forget")} onClick={() => void act(() => memoryApi.forget(owner, "MEMORY.md", entry.line))}><X size={13} /></button>
    </div>
    {history && <div className="memory-versions" aria-label={t("knowledge.memory.versions")}>
        <p className="memory-versions-label">{t("knowledge.memory.previous")}</p>
        {versions.map((version) => <div key={version.at} className="memory-version">
          <div className="min-w-0 flex-1"><p className="memory-note-text">{version.text}</p><p className="memory-meta">{when(version.at)}</p></div>
          <button type="button" className="memory-link" onClick={() => void act(() => memoryApi.restoreVersion(owner.id, entry.line, version.text)).then(() => setHistory(false))}>{t("knowledge.memory.restore")}</button>
        </div>)}
      </div>}
  </li>;
}

type NoteKeys = { next: number; rows: { key: string; line: string }[] };
/**
 * A stable key per note across reloads: the same line keeps its key, and a note whose line changed
 * keeps the key of the vanished line at its place. Updates `state` to the new list.
 */
function noteKeys(state: NoteKeys, entries: readonly MemoryEntry[]): string[] {
  const free = new Map<string, string[]>();
  for (const row of state.rows) free.set(row.line, [...free.get(row.line) ?? [], row.key]);
  const keys: (string | undefined)[] = entries.map((entry) => free.get(entry.line)?.shift());
  const used = new Set(keys.filter(Boolean));
  const vanished = state.rows.map((row, index) => ({ ...row, index })).filter((row) => !used.has(row.key));
  const result = keys.map((key, index) => {
    if (key) return key;
    const taken = vanished.find((row) => row.index === index && !used.has(row.key))?.key ?? `note-${state.next++}`;
    used.add(taken);
    return taken;
  });
  state.rows = entries.map((entry, index) => ({ key: result[index]!, line: entry.line }));
  return result;
}

/** A channel's team memory: facts every member reads, pinned ones first. */
export function TeamMemoryTab({ channel }: { channel: CrewChannel }) {
  const t = useT();
  const owner = { kind: "channel" as const, id: channel.id };
  const [data, setData] = useState<TeamOverview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const load = useCallback(() => void memoryApi.team(channel.id).then(setData, (error) => setProblem(problemOf(error))), [channel.id]);
  // Notes keep their row (and an open editor) when their text changes underneath.
  const keys = useRef<NoteKeys>({ next: 0, rows: [] });
  const ids = data ? noteKeys(keys.current, data.entries) : [];
  useMemoryChanged(owner, load);
  const act = async (action: () => Promise<unknown>) => {
    setProblem(null);
    try { await action(); } catch (error) { setProblem(problemOf(error)); } finally { load(); }
  };
  function add(event: FormEvent) {
    event.preventDefault();
    if (note.trim()) void act(async () => { await memoryApi.add(owner, note); setNote(""); });
  }
  if (!data) return problem ? <p role="alert" className="memory-problem">{problem}</p> : <p className="memory-empty">{t("knowledge.memory.loadingTeam")}</p>;
  const { capacity } = data;
  return <div className="memory-tab">
    <section aria-label={t("knowledge.memory.team")}>
      <h3>{t("knowledge.memory.team")}</h3>
      <form onSubmit={add} className="memory-add">
        <input className="memory-input" value={note} onChange={(event) => setNote(event.target.value)} placeholder={t("knowledge.memory.teamPlaceholder")} aria-label={t("knowledge.memory.newTeamNote")} maxLength={1000} />
        <Button type="submit" size="sm" disabled={!note.trim()}>{t("knowledge.add")}</Button>
      </form>
      {problem && <p role="alert" className="memory-problem">{problem}</p>}
      {data.entries.length ? <ul className="memory-notes" aria-label={t("knowledge.memory.teamNotes")}>
        {data.entries.map((entry, index) => <TeamNote key={ids[index]} entry={entry} owner={owner} versions={data.versions[entry.line] ?? []} act={act} />)}
      </ul> : <p className="memory-empty">{t("knowledge.memory.teamEmpty", { channel: channel.name })}</p>}
      {data.entries.length > 0 && <p className={capacity.cutLines ? "memory-problem" : "memory-meta"}>
        {[capacity.cutLines ? t("knowledge.memory.teamCut", { loaded: capacity.loadedLines, total: capacity.lines }) : capacity.lines === 1 ? t("knowledge.memory.teamLoadsOne") : t("knowledge.memory.teamLoadsAll", { count: capacity.lines }),
          t("knowledge.memory.characters", { chars: capacity.chars, maxChars: capacity.maxChars })].join(" · ")}
      </p>}
    </section>
    <WaitingProposals filter={{ target: "team", channelId: channel.id }} />
    <section aria-label={t("knowledge.memory.changes")}>
      <h3>{t("knowledge.memory.changes")}</h3>
      <MemoryJournal owner={owner} threads={teamFiles()} />
    </section>
  </div>;
}
