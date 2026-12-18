import { useEffect, useRef, useState, type FormEvent } from "react";
import { X } from "lucide-react";
import { DEPARTMENTS_FEATURE, loadedMemory, MEMORY_KINDS, MEMORY_LIMITS, type Department, type MemoryEntry, type MemoryKind } from "../../../../crew-departments.js";
import type { CrewView } from "../../slots/types.js";
import { useCrewFeatureEvent } from "../../view.js";
import { useT } from "../../locales/use-locale.js";
import { api, message, openDialog } from "./store.js";

/** The locale keys of each kind's label and hint. */
const KIND_LABELS: Record<MemoryKind, { label: string; hint: string }> = {
  people: { label: "teams.memory.people", hint: "teams.memory.peopleHint" },
  places: { label: "teams.memory.places", hint: "teams.memory.placesHint" },
  decisions: { label: "teams.memory.decisions", hint: "teams.memory.decisionsHint" },
  terms: { label: "teams.memory.terms", hint: "teams.memory.termsHint" },
};
const day = new Intl.DateTimeFormat(undefined, { dateStyle: "medium" });

function EntryForm({ initial, action, save, cancel }: { initial?: MemoryEntry; action: string; save: (draft: { kind: MemoryKind; name: string; detail: string }) => Promise<void>; cancel?: () => void }) {
  const t = useT();
  const [kind, setKind] = useState<MemoryKind>(initial?.kind ?? "people");
  const [name, setName] = useState(initial?.name ?? "");
  const [detail, setDetail] = useState(initial?.detail ?? "");
  const [busy, setBusy] = useState(false);
  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    try { await save({ kind, name, detail }); if (!initial) { setName(""); setDetail(""); } } finally { setBusy(false); }
  }
  return <form className="crew-memory-form" onSubmit={(event) => void submit(event)} aria-label={initial ? t("crew.editor.editNamed", { name: initial.name }) : t("teams.memory.add")}>
    <div className="flex gap-2">
      <label className="crew-field w-[132px] shrink-0">{t("teams.memory.kind")}<select value={kind} onChange={(event) => setKind(event.target.value as MemoryKind)}>
        {MEMORY_KINDS.map((value) => <option key={value} value={value}>{t(KIND_LABELS[value].label)}</option>)}</select></label>
      <label className="crew-field min-w-0 flex-1">{t("crew.editor.name")}<input value={name} maxLength={MEMORY_LIMITS.name} required onChange={(event) => setName(event.target.value)} placeholder={t("teams.memory.namePlaceholder")} /></label>
    </div>
    <label className="crew-field">{t("teams.memory.detail")}<textarea rows={2} maxLength={MEMORY_LIMITS.detail} required value={detail} onChange={(event) => setDetail(event.target.value)} placeholder={t("teams.memory.detailPlaceholder")} /></label>
    <div className="flex justify-end gap-2">
      {cancel && <button type="button" className="button" onClick={cancel}>{t("common.cancel")}</button>}
      <button type="submit" className="button" disabled={busy || !name.trim() || !detail.trim()}>{busy ? t("teams.dialog.saving") : action}</button>
    </div>
  </form>;
}

/** What a department remembers: proposals waiting for review, entries by kind, and a form to add one. */
export function MemoryDialog({ view, department }: { view: CrewView; department: Department }) {
  const t = useT();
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
  const name = (from: string) => from === "user" ? t("teams.memory.you") : view.roster.bots.find((bot) => bot.id === from)?.name ?? t("shell.someone");
  const pending = entries?.filter((entry) => entry.status === "pending") ?? [];
  const accepted = entries?.filter((entry) => entry.status === "accepted") ?? [];
  const budget = loadedMemory(accepted);
  return <dialog ref={dialog} className="crew-dialog crew-memory" aria-label={t("teams.memory.title", { name: department.name })} onClose={() => openDialog(null)}>
    <header className="crew-memory-head"><h2>{t("teams.memory.title", { name: department.name })}</h2>
      <button type="button" className="icon-button ms-auto" aria-label={t("crew.editor.close")} onClick={() => dialog.current?.close()}><X size={16} /></button></header>
    <div className="crew-fields">
      <p className="text-xs leading-5 text-muted">{t("teams.memory.intro", { name: department.name })}</p>
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      {pending.length > 0 && <section aria-label={t("teams.map.waitingForYou")}>
        <h3 className="crew-memory-title">{t("teams.map.waitingForYou")}</h3>
        {pending.map((entry) => <div key={entry.id} className="crew-memory-entry">
          <div className="min-w-0 flex-1">
            <p className="text-[13px]"><span className="text-muted">{t(KIND_LABELS[entry.kind].label)} · </span><strong>{entry.forgets ? t("teams.memory.forgetNamed", { name: entry.name }) : entry.name}</strong>{entry.aliases.length > 0 && <span className="text-muted"> {t("teams.memory.also", { names: entry.aliases.join(", ") })}</span>}</p>
            <p className="text-xs leading-5 text-ink-soft">{entry.detail}</p>
            <p className="text-[11px] text-muted">{entry.quote ? t("teams.memory.fromQuote", { name: name(entry.from), quote: entry.quote }) : t("teams.memory.from", { name: name(entry.from) })}</p>
          </div>
          <span className="flex shrink-0 gap-1 self-start">
            <button type="button" className="button" onClick={() => void run(() => api.acceptMemory(department.id, entry.id))}>{entry.forgets ? t("teams.memory.forget") : t("teams.memory.remember")}</button>
            <button type="button" className="button" onClick={() => void run(() => api.skipMemory(department.id, entry.id))}>{t("teams.memory.skip")}</button>
          </span>
        </div>)}
      </section>}
      {entries && !accepted.length && !pending.length && <p className="py-2 text-xs text-muted">{t("teams.memory.empty")}</p>}
      {MEMORY_KINDS.map((kind) => {
        const list = accepted.filter((entry) => entry.kind === kind);
        if (!list.length) return null;
        return <section key={kind} aria-label={t(KIND_LABELS[kind].label)}>
          <h3 className="crew-memory-title">{t(KIND_LABELS[kind].label)}<span>{t(KIND_LABELS[kind].hint)}</span></h3>
          {list.map((entry) => editing === entry.id
            ? <EntryForm key={entry.id} initial={entry} action={t("common.save")} cancel={() => setEditing(null)}
              save={(draft) => run(() => api.editMemory(department.id, entry.id, draft, entry.updatedAt)).then(() => setEditing(null))} />
            : <div key={entry.id} className="crew-memory-entry">
              <div className="min-w-0 flex-1">
                <p className="text-[13px]"><strong>{entry.name}</strong>{entry.pinned && <span className="text-muted"> · {t("teams.memory.pinned")}</span>}</p>
                <p className="text-xs leading-5 text-ink-soft">{entry.detail}</p>
                <p className="text-[11px] text-muted">{name(entry.from)} · {day.format(entry.updatedAt)} · {budget.lines.some((line) => line.includes(`] ${entry.name}`)) ? t("teams.memory.loaded") : t("teams.memory.searchable")}</p>
                {history === entry.id && <ul className="mt-1">{entry.versions.map((version, index) => ({ version, index })).reverse().map(({ version, index }) => <li key={index} className="flex items-center gap-2 py-1 text-[11px] text-muted">
                  <span className="min-w-0 flex-1 truncate">{day.format(version.at)}: {version.detail}</span>
                  <button type="button" className="crew-memory-link" onClick={() => void run(() => api.restoreMemory(department.id, entry.id, index))}>{t("teams.memory.restore")}</button>
                </li>)}</ul>}
              </div>
              <span className="flex shrink-0 gap-1 self-start">
                <button type="button" className="crew-memory-link" onClick={() => setEditing(entry.id)}>{t("common.edit")}</button>
                <button type="button" className="crew-memory-link" onClick={() => void run(() => api.pinMemory(department.id, entry.id, !entry.pinned))}>{entry.pinned ? t("crew.sidebar.unpin") : t("crew.sidebar.pin")}</button>
                {entry.versions.length > 0 && <button type="button" className="crew-memory-link" aria-expanded={history === entry.id} onClick={() => setHistory(history === entry.id ? null : entry.id)}>{t("teams.memory.versions")}</button>}
                <button type="button" className="crew-memory-link" data-danger="" onClick={() => void view.confirm({ title: t("teams.memory.removeTitle", { name: entry.name }), body: t("teams.memory.removeBody", { name: department.name }), action: t("common.remove"), danger: true })
                  .then((yes) => { if (yes) void run(() => api.removeMemory(department.id, entry.id)); })}>{t("common.remove")}</button>
              </span>
            </div>)}
        </section>;
      })}
      {budget.total > 0 && <p className="text-[11px] text-muted">{t("teams.memory.budget", { loaded: budget.loaded, count: budget.total })}</p>}
      <section aria-label={t("teams.memory.add")}><h3 className="crew-memory-title">{t("teams.memory.add")}</h3>
        <EntryForm action={t("teams.map.add")} save={(draft) => run(() => api.addMemory(department.id, draft))} /></section>
    </div>
  </dialog>;
}
