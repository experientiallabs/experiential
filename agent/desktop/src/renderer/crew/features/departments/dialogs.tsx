import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { X } from "lucide-react";
import { byteLength, MAX_DEPARTMENT_INSTRUCTIONS, MAX_DEPARTMENT_NAME, type Department } from "../../../../crew-departments.js";
import type { CrewBot } from "../../../../shared.js";
import { ModelPicker } from "../../../components/ModelPicker.js";
import { BotAvatar } from "../../Avatar.js";
import { BotEditor } from "../../Editors.js";
import { ConfirmDialog } from "../../ConfirmDialog.js";
import type { CrewView } from "../../slots/types.js";
import { useT } from "../../locales/use-locale.js";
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
  const t = useT();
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
      <header><h2>{title}</h2><button type="button" className="icon-button ml-auto" aria-label={t("crew.editor.close")} onClick={close}><X size={16} /></button></header>
      <div className="crew-fields">
        {children}
        {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
      </div>
      <footer>
        <button type="button" className="button" onClick={close}>{t("common.cancel")}</button>
        <button type="submit" className={danger ? "button crew-danger-button" : "button primary"} disabled={busy || disabled}>{busy ? t("teams.dialog.saving") : action}</button>
      </footer>
    </form>
  </dialog>;
}

/** A checklist of bots with avatars and roles. */
function BotChecklist({ bots, chosen, toggle, label, note }: { bots: CrewBot[]; chosen: ReadonlySet<string>; toggle: (id: string, on: boolean) => void; label: string; note?: (bot: CrewBot) => string | undefined }) {
  const t = useT();
  if (!bots.length) return <p className="text-xs text-muted">{t("teams.dialog.noBots")}</p>;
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
  const t = useT();
  const [name, setName] = useState("");
  const [chosen, toggle] = useChosen(preset ?? []);
  const note = (bot: CrewBot) => { const from = departmentOf(list, bot.id); return from ? t("teams.dialog.inDepartment", { name: from.name }) : undefined; };
  return <Dialog title={t("teams.dept.create")} action={t("teams.dept.create")} disabled={!name.trim()} submit={async () => {
    await api.create(name, [...chosen]); await reload();
  }}>
    <label className="crew-field">{t("teams.dialog.name")}<input value={name} maxLength={MAX_DEPARTMENT_NAME} required autoFocus onChange={(event) => setName(event.target.value)} placeholder={t("teams.dialog.namePlaceholder")} /></label>
    <div className="crew-field">{t("teams.dialog.existingBots")}<span className="crew-field-hint">{t("teams.dialog.existingBotsHint")}</span>
      <BotChecklist bots={view.roster.bots} chosen={chosen} toggle={toggle} label={t("teams.dialog.botsToMove")} note={note} /></div>
  </Dialog>;
}

function Members({ view, list, department }: { view: CrewView; list: Department[]; department: Department }) {
  const t = useT();
  const [chosen, toggle] = useChosen(department.botIds);
  const changed = chosen.size !== department.botIds.length || department.botIds.some((id) => !chosen.has(id));
  const note = (bot: CrewBot) => { const from = departmentOf(list, bot.id); return from && from.id !== department.id ? t("teams.dialog.inDepartment", { name: from.name }) : undefined; };
  return <Dialog title={department.botIds.length ? t("teams.dept.menu.editBots") : t("teams.dept.menu.addBots")} action={t("common.save")} disabled={!changed} submit={async () => {
    await api.setBots(department.id, [...chosen]); await reload();
  }}>
    <p className="text-xs font-normal text-muted">{t("teams.dialog.membersHint", { name: department.name })}</p>
    <BotChecklist bots={view.roster.bots} chosen={chosen} toggle={toggle} label={t("teams.dialog.botsIn", { name: department.name })} note={note} />
    <button type="button" className="button self-start" onClick={() => openDialog({ kind: "new-bot", id: department.id })}>{t("teams.dialog.newBotIn", { name: department.name })}</button>
  </Dialog>;
}

function Instructions({ view, department }: { view: CrewView; department: Department }) {
  const t = useT();
  const [text, setText] = useState(department.instructions);
  const bytes = byteLength(text), over = bytes > MAX_DEPARTMENT_INSTRUCTIONS, dirty = text !== department.instructions;
  return <Dialog title={t("teams.dialog.instructionsTitle", { name: department.name })} action={t("teams.dialog.saveInstructions")} disabled={!dirty || over}
    guard={() => !dirty || view.confirm({ title: t("teams.dialog.discardTitle"), body: t("teams.dialog.discardBody"), action: t("hold.discard"), danger: true })}
    submit={async () => { await api.setInstructions(department.id, text); await reload(); }}>
    <label className="crew-field">{t("crew.profile.instructions")}
      <span className="crew-field-hint">{t("teams.dialog.instructionsHint")}</span>
      <textarea className="font-mono" rows={12} value={text} onChange={(event) => setText(event.target.value)} autoFocus
        placeholder={t("teams.dialog.instructionsPlaceholder")} />
    </label>
    <p className="flex text-[11px] font-normal text-muted">
      <span>{department.instructionsSavedAt ? t("teams.dialog.lastSaved", { when: time.format(department.instructionsSavedAt) }) : t("teams.dialog.notSaved")}</span>
      <span className={`ml-auto tabular-nums ${over ? "text-danger" : ""}`}>{t("teams.dialog.bytes", { used: bytes, max: MAX_DEPARTMENT_INSTRUCTIONS })}</span>
    </p>
  </Dialog>;
}

function Defaults({ view, department }: { view: CrewView; department: Department }) {
  const t = useT();
  const [model, setModel] = useState(department.defaults.model ?? "");
  const [instructions, setInstructions] = useState(department.defaults.instructions ?? "");
  return <Dialog title={t("teams.dialog.defaultsTitle", { name: department.name })} action={t("teams.dialog.saveDefaults")}
    submit={async () => { await api.setDefaults(department.id, { ...(model ? { model } : {}), ...(instructions.trim() ? { instructions } : {}) }); await reload(); }}>
    <p className="text-xs font-normal text-muted">{t("teams.dialog.defaultsHint", { name: department.name })}</p>
    <div className="crew-field">{t("crew.editor.model")}
      <label className="flex items-center gap-2 font-normal"><input type="checkbox" checked={!model} onChange={(event) => setModel(event.target.checked ? "" : view.state.models[0]?.id ?? "")} />{t("teams.dialog.noDefault")}</label>
      {model && <ModelPicker models={view.state.models} promotionStatus={view.state.promotionStatus} value={model} onChange={setModel} disabled={!view.state.models.length} />}
    </div>
    <label className="crew-field">{t("crew.editor.personality")}<textarea rows={5} maxLength={4000} value={instructions} onChange={(event) => setInstructions(event.target.value)} placeholder={t("teams.dialog.personalityPlaceholder")} /></label>
  </Dialog>;
}

function Rename({ department }: { department: Department }) {
  const t = useT();
  const [name, setName] = useState(department.name);
  return <Dialog title={t("teams.dialog.renameTitle")} action={t("teams.dialog.saveName")} disabled={!name.trim() || name.trim() === department.name}
    submit={async () => { await api.rename(department.id, name); await reload(); }}>
    <label className="crew-field">{t("teams.dialog.name")}<input value={name} maxLength={MAX_DEPARTMENT_NAME} required autoFocus onChange={(event) => setName(event.target.value)} /></label>
  </Dialog>;
}

/** Deleting a department asks with the app's one confirm dialog. */
function Delete({ department, view }: { department: Department; view: CrewView }) {
  const t = useT();
  return <ConfirmDialog request={{ title: t("teams.dialog.deleteTitle", { name: department.name }), action: t("teams.dialog.deleteAction"), danger: true,
    body: department.botIds.length ? t("teams.dialog.deleteBody") : t("teams.dialog.deleteEmptyBody") }}
    answer={(confirmed) => {
      openDialog(null);
      if (confirmed) void api.remove(department.id).then(reload).catch((error) => view.report(message(error)));
    }} />;
}

function MoveBot({ list, bot }: { list: Department[]; bot: CrewBot }) {
  const t = useT();
  const from = departmentOf(list, bot.id);
  const [choice, setChoice] = useState<string>(from?.id ?? "");
  const [name, setName] = useState("");
  return <Dialog title={t("teams.dialog.moveTitle", { name: bot.name })} action={t("teams.dialog.moveBot")} disabled={choice === "new" ? !name.trim() : choice === (from?.id ?? "")}
    submit={async () => {
      if (choice === "new") await api.create(name, [bot.id]);
      else if (choice === "") await api.release([bot.id]);
      else await api.moveBots(choice, [bot.id]);
      await reload();
    }}>
    <div className="crew-members" role="radiogroup" aria-label={t("teams.dept.title")}>
      {list.map((entry) => <label key={entry.id}><input type="radio" name="department" checked={choice === entry.id} onChange={() => setChoice(entry.id)} />
        <span className="crew-dept-dot" data-color={entry.color ?? undefined} aria-hidden="true" /><span className="flex-1">{entry.name}</span>
        <span className="text-[11px] text-muted">{entry.botIds.length}</span></label>)}
      <label><input type="radio" name="department" checked={choice === ""} onChange={() => setChoice("")} /><span className="flex-1">{t("teams.dialog.noDepartment")}</span></label>
      <label><input type="radio" name="department" checked={choice === "new"} onChange={() => setChoice("new")} /><span className="flex-1">{t("teams.dialog.newDepartment")}</span></label>
    </div>
    {choice === "new" && <label className="crew-field">{t("teams.dialog.name")}<input value={name} maxLength={MAX_DEPARTMENT_NAME} autoFocus onChange={(event) => setName(event.target.value)} /></label>}
  </Dialog>;
}

/** A drag on the team map asks before it moves a bot, with the app's one confirm dialog. */
function ConfirmMove({ bot, to, announce, view }: { bot: CrewBot; to: Department; announce: (text: string) => void; view: CrewView }) {
  const t = useT();
  return <ConfirmDialog request={{ title: t("teams.dialog.confirmMoveTitle", { name: bot.name, department: to.name }), action: t("teams.dialog.moveBot"),
    body: t("teams.dialog.confirmMoveBody", { name: bot.name, department: to.name }) }}
    answer={(confirmed) => {
      openDialog(null);
      if (!confirmed) { announce(t("teams.map.moveCancelled")); return; }
      void api.moveBots(to.id, [bot.id]).then(reload).then(() => announce(t("teams.dialog.moved", { name: bot.name, department: to.name })), (error) => view.report(message(error)));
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
