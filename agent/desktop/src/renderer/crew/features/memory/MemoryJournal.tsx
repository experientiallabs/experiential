import { useCallback, useState } from "react";
import type { JournalView } from "../../../../main/crew-features/memory.js";
import { memoryApi, problemOf, useMemoryChanged, when, type MemoryOwner } from "./api.js";

const SOURCE: Record<JournalView["source"], string> = { panel: "in Memory", chat: "in chat", tidy: "tidy-up", undo: "undo", noticed: "noticed in a chat", organized: "filed into topics", accepted: "accepted by you" };

/** A memory file's name as a person reads it. */
export function fileLabel(path: string, threads: Record<string, string> = {}): string {
  if (threads[path] && !path.startsWith("threads/")) return threads[path]!;
  if (path === "MEMORY.md") return "MEMORY.md";
  if (path === "archive.md") return "the archive";
  if (path === "ABOUT.md") return "About you";
  if (path.startsWith("topics/")) return `topic ${path.slice(7, -3)}`;
  if (path.startsWith("threads/")) return threads[path] ? `notes for ${threads[path]}` : "conversation notes";
  return path;
}

const capital = (text: string) => `${text.charAt(0).toUpperCase()}${text.slice(1)}`;
const lines = (count: number) => `${count} ${count === 1 ? "line" : "lines"}`;
export function journalText(row: JournalView, threads?: Record<string, string>): string {
  const name = fileLabel(row.path, threads);
  if (row.source === "undo") return `${row.who} undid a change to ${name}`;
  if (row.change === "created") return `${row.who} created ${name}`;
  if (row.change === "deleted") return `${row.who} deleted ${name}`;
  if (row.added && row.removed) return `${row.who} rewrote ${lines(Math.max(row.added, row.removed))} in ${name}`;
  return row.added ? `${row.who} added ${lines(row.added)} to ${name}` : `${row.who} removed ${lines(row.removed)} from ${name}`;
}

/** Every change to these memory files, newest first, each with its own Undo. */
export function MemoryJournal({ owner, threads, limit = 6 }: { owner: MemoryOwner; threads?: Record<string, string>; limit?: number }) {
  const [rows, setRows] = useState<JournalView[] | null>(null);
  const [all, setAll] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [note, setNote] = useState<{ id: string; text: string; problem: boolean } | null>(null);
  const load = useCallback(() => void memoryApi.journal(owner).then(setRows, () => setRows([])), [owner.kind, owner.kind === "person" ? "" : owner.id]);
  useMemoryChanged(owner, load);
  async function undo(row: JournalView) {
    setBusy(row.id); setNote(null);
    try { setNote({ id: row.id, text: await memoryApi.undo(owner, row.id), problem: false }); }
    catch (error) { setNote({ id: row.id, text: problemOf(error), problem: true }); }
    finally { setBusy(null); load(); }
  }
  if (!rows) return null;
  if (!rows.length) return <p className="memory-empty">No changes yet.</p>;
  return <div className="memory-rows">
    {(all ? rows : rows.slice(0, limit)).map((row) => <div key={row.id} className="memory-change">
      <div className="memory-change-main">
        <p className="memory-change-text">{journalText(row, threads)}</p>
        <p className="memory-meta">{capital(when(row.at))} · {SOURCE[row.source]}{row.undone ? " · undone" : ""}</p>
        {(row.addedLines.length > 0 || row.removedLines.length > 0) && <details className="memory-diff">
          <summary>{[row.added ? `+${row.added}` : "", row.removed ? `-${row.removed}` : ""].filter(Boolean).join(" ")} · show what changed</summary>
          {row.removedLines.map((line, index) => <p key={`r${index}`} data-kind="removed">{line || " "}</p>)}
          {row.addedLines.map((line, index) => <p key={`a${index}`} data-kind="added">{line || " "}</p>)}
        </details>}
        {note?.id === row.id && <p role={note.problem ? "alert" : "status"} className={note.problem ? "memory-problem" : "memory-meta"}>{note.text}</p>}
      </div>
      {!row.undone && row.undoable && <button type="button" className="memory-link" disabled={busy !== null} onClick={() => void undo(row)}
        aria-label={`Undo: ${journalText(row, threads)}`}>{busy === row.id ? "Undoing..." : "Undo"}</button>}
    </div>)}
    {rows.length > limit && <button type="button" className="memory-link self-start" onClick={() => setAll(!all)}>{all ? "Show fewer" : `Show all ${rows.length}`}</button>}
  </div>;
}
