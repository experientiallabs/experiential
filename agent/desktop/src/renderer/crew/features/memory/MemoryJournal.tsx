import { useCallback, useState } from "react";
import type { JournalView } from "../../../../main/crew-features/memory.js";
import { memoryApi, problemOf, useMemoryChanged, when, type MemoryOwner } from "./api.js";
import { t as translate, useT } from "../../locales/use-locale.js";

const SOURCE: Record<JournalView["source"], string> = {
  panel: "knowledge.memory.source.panel", chat: "knowledge.memory.source.chat", tidy: "knowledge.memory.source.tidy", undo: "knowledge.memory.source.undo",
  noticed: "knowledge.memory.source.noticed", organized: "knowledge.memory.source.organized", accepted: "knowledge.memory.source.accepted",
};

/** A memory file's name as a person reads it. */
export function fileLabel(path: string, threads: Record<string, string> = {}): string {
  if (threads[path] && !path.startsWith("threads/")) return threads[path]!;
  if (path === "MEMORY.md") return "MEMORY.md";
  if (path === "archive.md") return translate("knowledge.memory.file.archive");
  if (path === "ABOUT.md") return translate("knowledge.memory.file.about");
  if (path.startsWith("topics/")) return translate("knowledge.memory.file.topic", { name: path.slice(7, -3) });
  if (path.startsWith("threads/")) return threads[path] ? translate("knowledge.memory.file.notesFor", { name: threads[path]! }) : translate("knowledge.memory.file.notes");
  return path;
}

const capital = (text: string) => `${text.charAt(0).toUpperCase()}${text.slice(1)}`;
export function journalText(row: JournalView, threads?: Record<string, string>): string {
  const vars = { who: row.who, file: fileLabel(row.path, threads) };
  if (row.source === "undo") return translate("knowledge.memory.journal.undid", vars);
  if (row.change === "created") return translate("knowledge.memory.journal.created", vars);
  if (row.change === "deleted") return translate("knowledge.memory.journal.deleted", vars);
  if (row.added && row.removed) return translate("knowledge.memory.journal.rewrote", { ...vars, count: Math.max(row.added, row.removed) });
  return row.added ? translate("knowledge.memory.journal.added", { ...vars, count: row.added }) : translate("knowledge.memory.journal.removed", { ...vars, count: row.removed });
}

/** Every change to these memory files, newest first, each with its own Undo. */
export function MemoryJournal({ owner, threads, limit = 6 }: { owner: MemoryOwner; threads?: Record<string, string>; limit?: number }) {
  const t = useT();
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
  if (!rows.length) return <p className="memory-empty">{t("knowledge.memory.journal.none")}</p>;
  return <div className="memory-rows">
    {(all ? rows : rows.slice(0, limit)).map((row) => <div key={row.id} className="memory-change">
      <div className="memory-change-main">
        <p className="memory-change-text">{journalText(row, threads)}</p>
        <p className="memory-meta">{[capital(when(row.at)), t(SOURCE[row.source]), row.undone ? t("knowledge.memory.journal.undoneTag") : ""].filter(Boolean).join(" · ")}</p>
        {(row.addedLines.length > 0 || row.removedLines.length > 0) && <details className="memory-diff">
          <summary>{t("knowledge.memory.journal.showChanged", { counts: [row.added ? `+${row.added}` : "", row.removed ? `-${row.removed}` : ""].filter(Boolean).join(" ") })}</summary>
          {row.removedLines.map((line, index) => <p key={`r${index}`} data-kind="removed">{line || " "}</p>)}
          {row.addedLines.map((line, index) => <p key={`a${index}`} data-kind="added">{line || " "}</p>)}
        </details>}
        {note?.id === row.id && <p role={note.problem ? "alert" : "status"} className={note.problem ? "memory-problem" : "memory-meta"}>{note.text}</p>}
      </div>
      {!row.undone && row.undoable && <button type="button" className="memory-link" disabled={busy !== null} onClick={() => void undo(row)}
        aria-label={t("knowledge.memory.journal.undoRow", { text: journalText(row, threads) })}>{t(busy === row.id ? "knowledge.undoing" : "knowledge.undo")}</button>}
    </div>)}
    {rows.length > limit && <button type="button" className="memory-link self-start" onClick={() => setAll(!all)}>{all ? t("knowledge.showFewer") : t("knowledge.showAll", { count: rows.length })}</button>}
  </div>;
}
