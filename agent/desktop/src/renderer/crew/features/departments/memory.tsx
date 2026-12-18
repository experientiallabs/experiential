import { useEffect, useRef, useState, type FormEvent } from "react";
import { X } from "lucide-react";
import { DEPARTMENTS_FEATURE, loadedMemory, MEMORY_KINDS, MEMORY_LIMITS, type Department, type MemoryEntry, type MemoryKind } from "../../../../crew-departments.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { api, message, openDialog } from "./store.js";

const KIND_LABELS: Record<MemoryKind, { label: string; hint: string }> = {
  people: { label: "People", hint: "Who they are and how to work with them" },
  places: { label: "Places", hint: "Sites, folders, systems and where things live" },
  decisions: { label: "Decisions", hint: "What was decided and why" },
  terms: { label: "Terms", hint: "Words and names this team uses" },
};
const day = new Intl.DateTimeFormat(undefined, { dateStyle: "medium" });

function EntryForm({ initial, action, save, cancel }: { initial?: MemoryEntry; action: string; save: (draft: { kind: MemoryKind; name: string; detail: string }) => Promise<void>; cancel?: () => void }) {
  const [kind, setKind] = useState<MemoryKind>(initial?.kind ?? "people");
  const [name, setName] = useState(initial?.name ?? "");
  const [detail, setDetail] = useState(initial?.detail ?? "");
  const [busy, setBusy] = useState(false);
  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    try { await save({ kind, name, detail }); if (!initial) { setName(""); setDetail(""); } } finally { setBusy(false); }
  }
  return <form className="crew-memory-form" onSubmit={(event) => void submit(event)} aria-label={initial ? `Edit ${initial.name}` : "Add an entry"}>
    <div className="flex gap-2">
      <label className="crew-field w-[132px] shrink-0">Kind<select value={kind} onChange={(event) => setKind(event.target.value as MemoryKind)}>
        {MEMORY_KINDS.map((value) => <option key={value} value={value}>{KIND_LABELS[value].label}</option>)}</select></label>
      <label className="crew-field min-w-0 flex-1">Name<input value={name} maxLength={MEMORY_LIMITS.name} required onChange={(event) => setName(event.target.value)} placeholder="Dana Ruiz" /></label>
    </div>
    <label className="crew-field">Detail<textarea rows={2} maxLength={MEMORY_LIMITS.detail} required value={detail} onChange={(event) => setDetail(event.target.value)} placeholder="What every bot should know about it" /></label>
    <div className="flex justify-end gap-2">
      {cancel && <button type="button" className="button" onClick={cancel}>Cancel</button>}
      <button type="submit" className="button" disabled={busy || !name.trim() || !detail.trim()}>{busy ? "Saving..." : action}</button>
    </div>
  </form>;
}

/** What a department remembers: proposals waiting for review, entries by kind, and a form to add one. */
export function MemoryDialog({ view, department }: { view: CrewView; department: Department }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [entries, setEntries] = useState<MemoryEntry[] | null>(null);
  const [problem, setProblem] = useState("");
  const [editing, setEditing] = useState<string | null>(null);
  const [history, setHistory] = useState<string | null>(null);
  const load = () => void api.memory(department.id).then(setEntries, (error) => setProblem(message(error)));
  useEffect(() => { dialog.current?.showModal(); load(); }, []);
  useCrewFeatureEvent(DEPARTMENTS_FEATURE, "memory", (payload) => { if ((payload as { departmentId?: string })?.departmentId === department.id) load(); });
  const run = async (action: () => Promise<MemoryEntry[]>) => {
    setProblem("");
    try { setEntries(await action()); } catch (error) { setProblem(message(error)); }
  };
  const name = (from: string) => from === "user" ? "You" : view.roster.bots.find((bot) => bot.id === from)?.name ?? "A bot";
  const pending = entries?.filter((entry) => entry.status === "pending") ?? [];
  const accepted = entries?.filter((entry) => entry.status === "accepted") ?? [];
  const budget = loadedMemory(accepted);
  return <dialog ref={dialog} className="crew-dialog crew-memory" aria-label={`${department.name} department memory`} onClose={() => openDialog(null)}>
    <header className="crew-memory-head"><h2>{department.name} department memory</h2>
      <button type="button" className="icon-button ml-auto" aria-label="Close" onClick={() => dialog.current?.close()}><X size={16} /></button></header>
    <div className="crew-fields">
      <p className="text-xs leading-5 text-muted">Facts every bot in {department.name} shares. What a bot proposes waits for you; what you add is shared at once.</p>
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      {pending.length > 0 && <section aria-label="Waiting for you">
        <h3 className="crew-memory-title">Waiting for you</h3>
        {pending.map((entry) => <div key={entry.id} className="crew-memory-entry">
          <div className="min-w-0 flex-1">
            <p className="text-[13px]"><span className="text-muted">{KIND_LABELS[entry.kind].label} · </span><strong>{entry.forgets ? `Forget ${entry.name}` : entry.name}</strong>{entry.aliases.length > 0 && <span className="text-muted"> also {entry.aliases.join(", ")}</span>}</p>
            <p className="text-xs leading-5 text-ink-soft">{entry.detail}</p>
            <p className="text-[11px] text-muted">from {name(entry.from)}{entry.quote ? `: “${entry.quote}”` : ""}</p>
          </div>
          <span className="flex shrink-0 gap-1 self-start">
            <button type="button" className="button" onClick={() => void run(() => api.acceptMemory(department.id, entry.id))}>{entry.forgets ? "Forget" : "Remember"}</button>
            <button type="button" className="button" onClick={() => void run(() => api.skipMemory(department.id, entry.id))}>Skip</button>
          </span>
        </div>)}
      </section>}
      {entries && !accepted.length && !pending.length && <p className="py-2 text-xs text-muted">Nothing shared yet. Add what every bot here should know.</p>}
      {MEMORY_KINDS.map((kind) => {
        const list = accepted.filter((entry) => entry.kind === kind);
        if (!list.length) return null;
        return <section key={kind} aria-label={KIND_LABELS[kind].label}>
          <h3 className="crew-memory-title">{KIND_LABELS[kind].label}<span>{KIND_LABELS[kind].hint}</span></h3>
          {list.map((entry) => editing === entry.id
            ? <EntryForm key={entry.id} initial={entry} action="Save" cancel={() => setEditing(null)}
              save={(draft) => run(() => api.editMemory(department.id, entry.id, draft, entry.updatedAt)).then(() => setEditing(null))} />
            : <div key={entry.id} className="crew-memory-entry">
              <div className="min-w-0 flex-1">
                <p className="text-[13px]"><strong>{entry.name}</strong>{entry.pinned && <span className="text-muted"> · pinned</span>}</p>
                <p className="text-xs leading-5 text-ink-soft">{entry.detail}</p>
                <p className="text-[11px] text-muted">{name(entry.from)} · {day.format(entry.updatedAt)} · {budget.lines.some((line) => line.includes(`] ${entry.name}`)) ? "Loaded" : "Searchable"}</p>
                {history === entry.id && <ul className="mt-1">{entry.versions.map((version, index) => ({ version, index })).reverse().map(({ version, index }) => <li key={index} className="flex items-center gap-2 py-1 text-[11px] text-muted">
                  <span className="min-w-0 flex-1 truncate">{day.format(version.at)}: {version.detail}</span>
                  <button type="button" className="crew-memory-link" onClick={() => void run(() => api.restoreMemory(department.id, entry.id, index))}>Restore text</button>
                </li>)}</ul>}
              </div>
              <span className="flex shrink-0 gap-1 self-start">
                <button type="button" className="crew-memory-link" onClick={() => setEditing(entry.id)}>Edit</button>
                <button type="button" className="crew-memory-link" onClick={() => void run(() => api.pinMemory(department.id, entry.id, !entry.pinned))}>{entry.pinned ? "Unpin" : "Pin"}</button>
                {entry.versions.length > 0 && <button type="button" className="crew-memory-link" aria-expanded={history === entry.id} onClick={() => setHistory(history === entry.id ? null : entry.id)}>Versions</button>}
                <button type="button" className="crew-memory-link" data-danger="" onClick={() => void view.confirm({ title: `Remove ${entry.name}?`, body: `Bots in ${department.name} will no longer know it.`, action: "Remove", danger: true })
                  .then((yes) => { if (yes) void run(() => api.removeMemory(department.id, entry.id)); })}>Remove</button>
              </span>
            </div>)}
        </section>;
      })}
      {budget.total > 0 && <p className="text-[11px] text-muted">{budget.loaded} of {budget.total} entries load into each turn. The others stay searchable; pin the essential ones to load them first.</p>}
      <section aria-label="Add an entry"><h3 className="crew-memory-title">Add an entry</h3>
        <EntryForm action="Add" save={(draft) => run(() => api.addMemory(department.id, draft))} /></section>
    </div>
  </dialog>;
}
