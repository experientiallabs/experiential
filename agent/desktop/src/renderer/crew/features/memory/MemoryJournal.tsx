import { useCallback, useState } from "react";
import type { JournalView } from "../../../../main/crew-features/memory.js";
import { memoryApi, problemOf, useMemoryChanged, when, type MemoryOwner } from "./api.js";
import { t as translate, useT } from "../../locales/use-locale.js";

const SOURCE: Record<JournalView["source"], string> = {
  panel: "knowledge.memory.source.panel", chat: "knowledge.memory.source.chat", tidy: "knowledge.memory.source.tidy", undo: "knowledge.memory.source.undo",
  noticed: "knowledge.memory.source.noticed", organized: "knowledge.memory.source.organized", accepted: "knowledge.memory.source.accepted",
  outside: "mem2.memory.source.outside",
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
  if (row.source === "outside") return translate("mem2.memory.journal.outside", vars);
  if (row.change === "created") return translate("knowledge.memory.journal.created", vars);
  if (row.change === "deleted") return translate("knowledge.memory.journal.deleted", vars);
  if (row.added && row.removed) return translate("knowledge.memory.journal.rewrote", { ...vars, count: Math.max(row.added, row.removed) });
  return row.added ? translate("knowledge.memory.journal.added", { ...vars, count: row.added }) : translate("knowledge.memory.journal.removed", { ...vars, count: row.removed });
}

/** One journal line: a single change, or consecutive same-kind changes folded into one ("You added 3 lines"). */
export interface JournalGroup { row: JournalView; ids: string[] }

const kindOf = (row: JournalView) => row.change !== "edited" || row.source === "undo" ? null : row.added && !row.removed ? "added" : row.removed && !row.added ? "removed" : null;

/** Folds runs of the same person adding (or removing) lines to the same file in the same way into one line. */
export function groupJournal(rows: JournalView[]): JournalGroup[] {
  const groups: JournalGroup[] = [];
  for (const row of rows) {
    const last = groups.at(-1);
    const kind = kindOf(row);
    if (last && kind && kindOf(last.row) === kind && last.row.who === row.who && last.row.path === row.path && last.row.source === row.source
      && Boolean(last.row.undone) === Boolean(row.undone) && last.row.undoable === row.undoable) {
      last.row = { ...last.row, added: last.row.added + row.added, removed: last.row.removed + row.removed,
        addedLines: [...last.row.addedLines, ...row.addedLines], removedLines: [...last.row.removedLines, ...row.removedLines] };
      last.ids.push(row.id);
    } else groups.push({ row, ids: [row.id] });
  }
  return groups;
}

/** Every change to these memory files, newest first, two lines each; Undo shows on hover. */
export function MemoryJournal({ owner, threads, limit = 6 }: { owner: MemoryOwner; threads?: Record<string, string>; limit?: number }) {
  const t = useT();
  const [rows, setRows] = useState<JournalView[] | null>(null);
  const [all, setAll] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [shown, setShown] = useState<string | null>(null);
  const [note, setNote] = useState<{ id: string; text: string; problem: boolean } | null>(null);
  const load = useCallback(() => void memoryApi.journal(owner).then(setRows, () => setRows([])), [owner.kind, owner.kind === "person" ? "" : owner.id]);
  useMemoryChanged(owner, load);
  async function undo(group: JournalGroup) {
    const id = group.row.id;
    setBusy(id); setNote(null);
    try {
      let text = "";
      for (const each of group.ids) text = await memoryApi.undo(owner, each);
      setNote({ id, text, problem: false });
    } catch (error) { setNote({ id, text: problemOf(error), problem: true }); }
    finally { setBusy(null); load(); }
  }
  if (!rows) return null;
  if (!rows.length) return <p className="memory-empty">{t("knowledge.memory.journal.none")}</p>;
  const groups = groupJournal(rows);
  return <div className="memory-rows">
    {(all ? groups : groups.slice(0, limit)).map((group) => {
      const { row } = group;
      const counts = [row.added ? `+${row.added}` : "", row.removed ? `-${row.removed}` : ""].filter(Boolean).join(" ");
      const lines = row.addedLines.length > 0 || row.removedLines.length > 0;
      const open = shown === row.id;
      return <div key={row.id} className="memory-change">
        <p className="memory-change-text">{journalText(row, threads)}</p>
        <p className="memory-meta">
          {[capital(when(row.at)), t(SOURCE[row.source]), row.undone ? t("knowledge.memory.journal.undoneTag") : "", lines ? counts : ""].filter(Boolean).join(" · ")}
          {lines && <>{" · "}<button type="button" className="memory-inline-link" aria-expanded={open} onClick={() => setShown(open ? null : row.id)}>{t(open ? "knowledge.memory.journal.hideChange" : "knowledge.memory.journal.showChange")}</button></>}
        </p>
        {open && <div className="memory-diff">
          {row.removedLines.map((line, index) => <p key={`r${index}`} data-kind="removed">{line || " "}</p>)}
          {row.addedLines.map((line, index) => <p key={`a${index}`} data-kind="added">{line || " "}</p>)}
        </div>}
        {note?.id === row.id && <p role={note.problem ? "alert" : "status"} className={note.problem ? "memory-problem" : "memory-meta"}>{note.text}</p>}
        {!row.undone && row.undoable && <button type="button" className="memory-link memory-change-undo" disabled={busy !== null} onClick={() => void undo(group)}
          aria-label={t("knowledge.memory.journal.undoRow", { text: journalText(row, threads) })}>{t(busy === row.id ? "knowledge.undoing" : "knowledge.undo")}</button>}
      </div>;
    })}
    {groups.length > limit && <button type="button" className="memory-link self-start" onClick={() => setAll(!all)}>{all ? t("knowledge.showFewer") : t("knowledge.showAll", { count: groups.length })}</button>}
  </div>;
}
