import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { X } from "lucide-react";
import { byteLength, MAX_DEPARTMENT_INSTRUCTIONS, MAX_DEPARTMENT_NAME, type Department } from "../../../../crew-departments.js";
import type { CrewBot } from "../../../../shared.js";
import { ModelPicker } from "../../../components/ModelPicker.js";
import { BotAvatar } from "../../Avatar.js";
import { BotEditor } from "../../Editors.js";
import { ConfirmDialog } from "../../ConfirmDialog.js";
import type { CrewView } from "../../slots/types.js";
import { api, departmentOf, message, openDialog, reload, type DepartmentDialog } from "./store.js";
import { CoordinationDialog } from "./coordination.js";
import { SaveTemplate } from "./templates.js";
import { BulkSettings } from "./bulk.js";
import { MemoryDialog } from "./memory.js";

const time = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

/** A modal form in Crew's dialog style. `guard` asks before closing with unsaved changes. */
export function Dialog({ title, action, submit, children, disabled, danger, guard, stay }: {
  title: string; action: string; submit: () => Promise<void>; children: ReactNode; disabled?: boolean; danger?: boolean; guard?: () => boolean | Promise<boolean>;
  /** Keeps the dialog open after this submit (a result to read before Done). */
  stay?: () => boolean;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => { dialog.current?.showModal(); }, []);
  const close = () => void Promise.resolve(guard ? guard() : true).then((leave) => { if (leave) dialog.current?.close(); });
  async function onSubmit(event: FormEvent) {
    event.preventDefault();
    setProblem(""); setBusy(true);
    try { await submit(); if (!stay?.()) dialog.current?.close(); } catch (error) { setProblem(message(error)); } finally { setBusy(false); }
  }
  return <dialog ref={dialog} className="crew-dialog" aria-label={title} onClose={() => openDialog(null)}
    onCancel={(event) => { if (guard) { event.preventDefault(); close(); } }}>
    <form onSubmit={(event) => void onSubmit(event)}>
      <header><h2>{title}</h2><button type="button" className="icon-button ml-auto" aria-label="Close" onClick={close}><X size={16} /></button></header>
      <div className="crew-fields">
        {children}
        {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      </div>
      <footer>
        <button type="button" className="button" onClick={close}>Cancel</button>
        <button type="submit" className={danger ? "button crew-danger-button" : "button primary"} disabled={busy || disabled}>{busy ? "Saving..." : action}</button>
      </footer>
    </form>
  </dialog>;
}

/** A checklist of bots with avatars and roles. */
function BotChecklist({ bots, chosen, toggle, label, note }: { bots: CrewBot[]; chosen: ReadonlySet<string>; toggle: (id: string, on: boolean) => void; label: string; note?: (bot: CrewBot) => string | undefined }) {
  if (!bots.length) return <p className="text-xs text-muted">No bots to choose yet.</p>;
  return <div className="crew-members" role="group" aria-label={label}>
    {bots.map((bot) => <label key={bot.id}>
      <input type="checkbox" checked={chosen.has(bot.id)} onChange={(event) => toggle(bot.id, event.target.checked)} aria-label={bot.name} />
      <BotAvatar bot={bot} size={24} />
      <span className="min-w-0 flex-1 truncate">{bot.name}{bot.role && <span className="ml-2 text-muted">{bot.role}</span>}</span>
      {note?.(bot) && <span className="shrink-0 text-[11px] text-muted">{note(bot)}</span>}
    </label>)}
  </div>;
}
function useChosen(initial: readonly string[]) {
  const [chosen, setChosen] = useState<ReadonlySet<string>>(new Set(initial));
  const toggle = (id: string, on: boolean) => setChosen((current) => { const next = new Set(current); if (on) next.add(id); else next.delete(id); return next; });
  return [chosen, toggle] as const;
}

function Create({ view, list, preset }: { view: CrewView; list: Department[]; preset?: string[] }) {
  const [name, setName] = useState("");
  const [chosen, toggle] = useChosen(preset ?? []);
  const note = (bot: CrewBot) => { const from = departmentOf(list, bot.id); return from ? `in ${from.name}` : undefined; };
  return <Dialog title="Create department" action="Create department" disabled={!name.trim()} submit={async () => {
    await api.create(name, [...chosen]); await reload();
  }}>
    <label className="crew-field">Department name<input value={name} maxLength={MAX_DEPARTMENT_NAME} required autoFocus onChange={(event) => setName(event.target.value)} placeholder="Research" /></label>
    <div className="crew-field">Existing bots<span className="crew-field-hint">Start empty, or move bots here now.</span>
      <BotChecklist bots={view.roster.bots} chosen={chosen} toggle={toggle} label="Bots to move" note={note} /></div>
  </Dialog>;
}

function Members({ view, list, department }: { view: CrewView; list: Department[]; department: Department }) {
  const [chosen, toggle] = useChosen(department.botIds);
  const changed = chosen.size !== department.botIds.length || department.botIds.some((id) => !chosen.has(id));
  const note = (bot: CrewBot) => { const from = departmentOf(list, bot.id); return from && from.id !== department.id ? `in ${from.name}` : undefined; };
  return <Dialog title={department.botIds.length ? "Add or remove bots" : "Add bots"} action="Save" disabled={!changed} submit={async () => {
    await api.setBots(department.id, [...chosen]); await reload();
  }}>
    <p className="text-xs font-normal text-muted">Checked bots belong to {department.name}. Unchecked bots belong to no department.</p>
    <BotChecklist bots={view.roster.bots} chosen={chosen} toggle={toggle} label={`Bots in ${department.name}`} note={note} />
    <button type="button" className="button self-start" onClick={() => openDialog({ kind: "new-bot", id: department.id })}>New bot in {department.name}</button>
  </Dialog>;
}

function Instructions({ view, department }: { view: CrewView; department: Department }) {
  const [text, setText] = useState(department.instructions);
  const bytes = byteLength(text), over = bytes > MAX_DEPARTMENT_INSTRUCTIONS, dirty = text !== department.instructions;
  return <Dialog title={`${department.name} shared instructions`} action="Save shared instructions" disabled={!dirty || over}
    guard={() => !dirty || view.confirm({ title: "Discard unsaved changes?", body: "Your changes to these shared instructions are not saved.", action: "Discard", danger: true })}
    submit={async () => { await api.setInstructions(department.id, text); await reload(); }}>
    <label className="crew-field">Instructions
      <span className="crew-field-hint">Every bot in this department reads these at the start of each turn.</span>
      <textarea className="font-mono" rows={12} value={text} onChange={(event) => setText(event.target.value)} autoFocus
        placeholder={"Goals: ...\nDecisions: ...\nPreferences: ..."} />
    </label>
    <p className="flex text-[11px] font-normal text-muted">
      <span>{department.instructionsSavedAt ? `Last saved ${time.format(department.instructionsSavedAt)}.` : "Not saved yet."}</span>
      <span className={`ml-auto tabular-nums ${over ? "text-danger" : ""}`}>{bytes.toLocaleString()} / {MAX_DEPARTMENT_INSTRUCTIONS.toLocaleString()} bytes</span>
    </p>
  </Dialog>;
}

function Defaults({ view, department }: { view: CrewView; department: Department }) {
  const [model, setModel] = useState(department.defaults.model ?? "");
  const [instructions, setInstructions] = useState(department.defaults.instructions ?? "");
  return <Dialog title={`${department.name} new bot defaults`} action="Save defaults"
    submit={async () => { await api.setDefaults(department.id, { ...(model ? { model } : {}), ...(instructions.trim() ? { instructions } : {}) }); await reload(); }}>
    <p className="text-xs font-normal text-muted">New bots made in {department.name} start with these unless you change them.</p>
    <div className="crew-field">Model
      <label className="flex items-center gap-2 font-normal"><input type="checkbox" checked={!model} onChange={(event) => setModel(event.target.checked ? "" : view.state.models[0]?.id ?? "")} />No default</label>
      {model && <ModelPicker models={view.state.models} promotionStatus={view.state.promotionStatus} value={model} onChange={setModel} disabled={!view.state.models.length} />}
    </div>
    <label className="crew-field">Personality<textarea rows={5} maxLength={4000} value={instructions} onChange={(event) => setInstructions(event.target.value)} placeholder="You keep answers short and cite sources." /></label>
  </Dialog>;
}

function Rename({ department }: { department: Department }) {
  const [name, setName] = useState(department.name);
  return <Dialog title="Rename department" action="Save name" disabled={!name.trim() || name.trim() === department.name}
    submit={async () => { await api.rename(department.id, name); await reload(); }}>
    <label className="crew-field">Department name<input value={name} maxLength={MAX_DEPARTMENT_NAME} required autoFocus onChange={(event) => setName(event.target.value)} /></label>
  </Dialog>;
}

/** Deleting a department asks with the app's one confirm dialog. */
function Delete({ department, view }: { department: Department; view: CrewView }) {
  return <ConfirmDialog request={{ title: `Delete ${department.name}?`, action: "Delete department", danger: true,
    body: department.botIds.length
      ? "Its bots stay, with their chats and channels, outside any department. Its shared instructions and defaults are deleted."
      : "This deletes the empty department and its shared instructions." }}
    answer={(confirmed) => {
      openDialog(null);
      if (confirmed) void api.remove(department.id).then(reload).catch((error) => view.report(message(error)));
    }} />;
}

function MoveBot({ list, bot }: { list: Department[]; bot: CrewBot }) {
  const from = departmentOf(list, bot.id);
  const [choice, setChoice] = useState<string>(from?.id ?? "");
  const [name, setName] = useState("");
  return <Dialog title={`Move ${bot.name} to a department`} action="Move bot" disabled={choice === "new" ? !name.trim() : choice === (from?.id ?? "")}
    submit={async () => {
      if (choice === "new") await api.create(name, [bot.id]);
      else if (choice === "") await api.release([bot.id]);
      else await api.moveBots(choice, [bot.id]);
      await reload();
    }}>
    <div className="crew-members" role="radiogroup" aria-label="Departments">
      {list.map((entry) => <label key={entry.id}><input type="radio" name="department" checked={choice === entry.id} onChange={() => setChoice(entry.id)} />
        <span className="crew-dept-dot" data-color={entry.color ?? undefined} aria-hidden="true" /><span className="flex-1">{entry.name}</span>
        <span className="text-[11px] text-muted">{entry.botIds.length}</span></label>)}
      <label><input type="radio" name="department" checked={choice === ""} onChange={() => setChoice("")} /><span className="flex-1">No department</span></label>
      <label><input type="radio" name="department" checked={choice === "new"} onChange={() => setChoice("new")} /><span className="flex-1">New department</span></label>
    </div>
    {choice === "new" && <label className="crew-field">Department name<input value={name} maxLength={MAX_DEPARTMENT_NAME} autoFocus onChange={(event) => setName(event.target.value)} /></label>}
  </Dialog>;
}

/** A drag on the team map asks before it moves a bot, with the app's one confirm dialog. */
function ConfirmMove({ bot, to, announce, view }: { bot: CrewBot; to: Department; announce: (text: string) => void; view: CrewView }) {
  return <ConfirmDialog request={{ title: `Move ${bot.name} to ${to.name}?`, action: "Move bot",
    body: `${bot.name} takes on ${to.name}'s shared instructions. Its chats and model stay as they are.` }}
    answer={(confirmed) => {
      openDialog(null);
      if (!confirmed) { announce("Move cancelled. Department membership is unchanged."); return; }
      void api.moveBots(to.id, [bot.id]).then(reload).then(() => announce(`${bot.name} moved to ${to.name}.`), (error) => view.report(message(error)));
    }} />;
}

/** A new bot made in a department: it joins the department and takes the defaults the editor left untouched. */
function NewBot({ view, department }: { view: CrewView; department: Department }) {
  const defaultModel = view.state.models.find((model) => model.id === "experiential-large")?.id ?? view.state.models[0]?.id ?? "";
  return <BotEditor bot={null} models={view.state.models} promotionStatus={view.state.promotionStatus} defaultModel={department.defaults.model ?? defaultModel}
    close={() => openDialog(null)} saved={(bot) => void (async () => {
      openDialog(null);
      try {
        await api.moveBots(department.id, [bot.id]);
        if (department.defaults.instructions && !bot.personality.trim()) {
          await window.desktop.crew.saveBot(bot.id, { name: bot.name, role: bot.role, personality: department.defaults.instructions, model: bot.model, color: bot.color });
        }
        await reload(); await view.refresh();
        view.select({ kind: "bot", id: bot.id });
      } catch (error) { view.report(message(error)); }
    })()} />;
}

/** The open dialog of the departments feature. */
export function DepartmentDialogs({ view, list, dialog, announce }: { view: CrewView; list: Department[]; dialog: DepartmentDialog | null; announce: (text: string) => void }) {
  if (!dialog) return null;
  const department = "id" in dialog ? list.find((entry) => entry.id === dialog.id) : undefined;
  const bot = "botId" in dialog ? view.roster.bots.find((entry) => entry.id === dialog.botId) : undefined;
  switch (dialog.kind) {
    case "create": return <Create view={view} list={list} preset={dialog.botIds} />;
    case "members": return department ? <Members key={department.id} view={view} list={list} department={department} /> : null;
    case "instructions": return department ? <Instructions view={view} department={department} /> : null;
    case "defaults": return department ? <Defaults view={view} department={department} /> : null;
    case "rename": return department ? <Rename department={department} /> : null;
    case "delete": return department ? <Delete department={department} view={view} /> : null;
    case "new-bot": return department ? <NewBot view={view} department={department} /> : null;
    case "memory": return department ? <MemoryDialog view={view} department={department} /> : null;
    case "bulk": return department ? <BulkSettings view={view} department={department} /> : null;
    case "template": return department ? <SaveTemplate view={view} department={department} /> : null;
    case "coordination": return <CoordinationDialog view={view} list={list} />;
    case "move-bot": return bot ? <MoveBot list={list} bot={bot} /> : null;
    case "confirm-move": {
      const to = list.find((entry) => entry.id === dialog.to);
      return bot && to ? <ConfirmMove bot={bot} to={to} announce={announce} view={view} /> : null;
    }
  }
}
