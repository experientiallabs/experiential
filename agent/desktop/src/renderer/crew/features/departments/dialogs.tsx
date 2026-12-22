import { useState, type ReactNode } from "react";
import { byteLength, MAX_DEPARTMENT_INSTRUCTIONS, MAX_DEPARTMENT_NAME, type Department } from "../../../../crew-departments.js";
import type { CrewBot } from "../../../../shared.js";
import { useModelName } from "../../../components/ModelPicker.js";
import { useConnectors } from "../../../components/Connectors.js";
import { APPROVAL_LEVELS, type ApprovalLevel } from "../../../../crew-chat-cards-types.js";
import { BotAvatar } from "../../Avatar.js";
import { BotEditor } from "../../Editors.js";
import { Button, Checkbox, ConfirmDialog, Dialog, RadioGroup, Select } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { useT } from "../../locales/use-locale.js";
import { api, departmentOf, message, openDialog, reload, type DepartmentDialog } from "./store.js";
import { CoordinationDialog } from "./coordination.js";
import { SaveTemplate } from "./templates.js";
import { BulkSettings } from "./bulk.js";
import { MemoryDialog } from "./memory.js";

const time = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

/**
 * A department form in the app's one dialog: title, the fields, then Cancel and the action. `guard` asks
 * before closing with unsaved changes; `dirty` keeps a stray backdrop click from closing it.
 */
export function FormDialog({ title, action, submit, children, disabled, danger, guard, dirty, stay }: {
  title: string; action: string; submit: () => Promise<void>; children: ReactNode; disabled?: boolean; danger?: boolean; guard?: () => boolean | Promise<boolean>; dirty?: boolean;
  /** Keeps the dialog open after this submit (a result to read before Done). */
  stay?: () => boolean;
}) {
  const t = useT();
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const close = () => void Promise.resolve(guard ? guard() : true).then((leave) => { if (leave) openDialog(null); });
  async function onSubmit() {
    if (busy || disabled) return;
    setProblem(""); setBusy(true);
    try { await submit(); if (!stay?.()) openDialog(null); } catch (error) { setProblem(message(error)); } finally { setBusy(false); }
  }
  return <Dialog title={title} onClose={close} onSubmit={() => void onSubmit()} dirty={dirty} closeLabel={t("crew.editor.close")}
    footer={<>
      <Button onClick={close}>{t("common.cancel")}</Button>
      <Button type="submit" variant={danger ? "danger" : "primary"} disabled={busy || disabled}>{busy ? t("teams.dialog.saving") : action}</Button>
    </>}>
    <div className="flex flex-col gap-4">
      {children}
      {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
    </div>
  </Dialog>;
}

/** A checklist of bots with avatars and roles. */
function BotChecklist({ bots, chosen, toggle, label, note }: { bots: CrewBot[]; chosen: ReadonlySet<string>; toggle: (id: string, on: boolean) => void; label: string; note?: (bot: CrewBot) => string | undefined }) {
  const t = useT();
  if (!bots.length) return <p className="text-xs text-muted">{t("teams.dialog.noBots")}</p>;
  return <div className="crew-members" role="group" aria-label={label}>
    {bots.map((bot) => <Checkbox key={bot.id} checked={chosen.has(bot.id)} onChange={(event) => toggle(bot.id, event.target.checked)} aria-label={bot.name}
      label={<span className="crew-member-line"><BotAvatar bot={bot} size={24} /><span className="min-w-0 flex-1 truncate">{bot.name}{bot.role && <span className="ms-2 text-muted">{bot.role}</span>}</span>
        {note?.(bot) && <span className="shrink-0 text-xs text-muted">{note(bot)}</span>}</span>} />)}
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
  return <FormDialog title={t("teams.dept.create")} action={t("teams.dept.create")} disabled={!name.trim()} submit={async () => {
    await api.create(name, [...chosen]); await reload();
  }}>
    <label className="crew-field">{t("teams.dialog.name")}<input value={name} maxLength={MAX_DEPARTMENT_NAME} required autoFocus onChange={(event) => setName(event.target.value)} placeholder={t("teams.dialog.namePlaceholder")} /></label>
    <div className="crew-field">{t("teams.dialog.existingBots")}<span className="crew-field-hint">{t("teams.dialog.existingBotsHint")}</span>
      <BotChecklist bots={view.roster.bots} chosen={chosen} toggle={toggle} label={t("teams.dialog.botsToMove")} note={note} /></div>
  </FormDialog>;
}

function Members({ view, list, department }: { view: CrewView; list: Department[]; department: Department }) {
  const t = useT();
  const [chosen, toggle] = useChosen(department.botIds);
  const changed = chosen.size !== department.botIds.length || department.botIds.some((id) => !chosen.has(id));
  const note = (bot: CrewBot) => { const from = departmentOf(list, bot.id); return from && from.id !== department.id ? t("teams.dialog.inDepartment", { name: from.name }) : undefined; };
  return <FormDialog title={department.botIds.length ? t("teams.dept.menu.editBots") : t("teams.dept.menu.addBots")} action={t("common.save")} disabled={!changed} submit={async () => {
    await api.setBots(department.id, [...chosen]); await reload();
  }}>
    <BotChecklist bots={view.roster.bots} chosen={chosen} toggle={toggle} label={t("teams.dialog.botsIn", { name: department.name })} note={note} />
    <Button size="sm" className="self-start" onClick={() => openDialog({ kind: "new-bot", id: department.id })}>{t("teams.dialog.newBotIn", { name: department.name })}</Button>
  </FormDialog>;
}

function Instructions({ view, department }: { view: CrewView; department: Department }) {
  const t = useT();
  const [text, setText] = useState(department.instructions);
  const bytes = byteLength(text), over = bytes > MAX_DEPARTMENT_INSTRUCTIONS, dirty = text !== department.instructions;
  return <FormDialog title={t("teams.dialog.instructionsTitle", { name: department.name })} action={t("teams.dialog.saveInstructions")} disabled={!dirty || over} dirty={dirty}
    guard={() => !dirty || view.confirm({ title: t("teams.dialog.discardTitle"), body: t("teams.dialog.discardBody"), action: t("hold.discard"), danger: true })}
    submit={async () => { await api.setInstructions(department.id, text); await reload(); }}>
    <label className="crew-field">{t("crew.profile.instructions")}
      <span className="crew-field-hint">{t("teams.dialog.instructionsHint")}</span>
      <textarea className="font-mono" rows={12} value={text} onChange={(event) => setText(event.target.value)} autoFocus
        placeholder={t("teams.dialog.instructionsPlaceholder")} />
    </label>
    <p className="flex text-xs text-muted">
      {department.instructionsSavedAt && <span>{t("teams.dialog.lastSaved", { when: time.format(department.instructionsSavedAt) })}</span>}
      {/* The size limit shows only near it. */}
      {bytes > MAX_DEPARTMENT_INSTRUCTIONS * 0.8 && <span className={`ms-auto tabular-nums ${over ? "text-danger" : ""}`}>{t("teams.dialog.bytes", { used: bytes, max: MAX_DEPARTMENT_INSTRUCTIONS })}</span>}
    </p>
  </FormDialog>;
}

function Defaults({ view, department }: { view: CrewView; department: Department }) {
  const t = useT();
  const modelName = useModelName();
  const [model, setModel] = useState(department.defaults.model ?? "");
  const [instructions, setInstructions] = useState(department.defaults.instructions ?? "");
  const [approval, setApproval] = useState<ApprovalLevel | "">(department.defaults.approval ?? "");
  const [apps, setApps] = useState<Set<string>>(() => new Set(department.defaults.connectors ?? []));
  // Each connected account of each app, as the bot settings list them (`<app>/<account>`).
  const { rows } = useConnectors();
  const accounts = rows.filter((row) => row.enabled !== false).flatMap((row) => (row.accounts ?? []).filter((account) => !account.signedOut)
    .map((account) => ({ key: `${row.id}/${account.connectionId}`, label: (row.accounts ?? []).length > 1 ? `${row.name} · ${account.label}` : row.name })));
  const options = [{ value: "", label: t("teams.dialog.noDefault") }, ...view.state.models.map((entry) => ({ value: entry.id, label: modelName(entry.id) })),
    ...model && !view.state.models.some((entry) => entry.id === model) ? [{ value: model, label: modelName(model) }] : []];
  return <FormDialog title={t("teams.dialog.defaultsTitle", { name: department.name })} action={t("teams.dialog.saveDefaults")}
    submit={async () => { await api.setDefaults(department.id, { ...(model ? { model } : {}), ...(instructions.trim() ? { instructions } : {}),
      ...(approval ? { approval } : {}), ...(apps.size ? { connectors: [...apps] } : {}) }); await reload(); }}>
    <div className="crew-field">{t("crew.editor.model")}
      <Select label={t("crew.editor.model")} value={model} options={options} onChange={setModel} />
    </div>
    <label className="crew-field">{t("crew.editor.personality")}<textarea rows={5} maxLength={4000} value={instructions} onChange={(event) => setInstructions(event.target.value)} placeholder={t("teams.dialog.personalityPlaceholder")} /></label>
    <div className="crew-field">{t("chatui.approvalLevel.label")}
      <Select<ApprovalLevel | ""> label={t("chatui.approvalLevel.label")} value={approval} onChange={setApproval}
        options={[{ value: "", label: t("teams.dialog.noDefault") }, ...APPROVAL_LEVELS.map((level) => ({ value: level, label: t(`chatui.approvalLevel.${level}`) }))]} />
    </div>
    {accounts.length > 0 && <div className="crew-field" role="group" aria-label={t("roster.defaults.apps")}>{t("roster.defaults.apps")}
      {accounts.map((account) => <Checkbox key={account.key} label={account.label} checked={apps.has(account.key)}
        onChange={(event) => setApps((current) => { const next = new Set(current); if (event.target.checked) next.add(account.key); else next.delete(account.key); return next; })} />)}
    </div>}
  </FormDialog>;
}

function Rename({ department }: { department: Department }) {
  const t = useT();
  const [name, setName] = useState(department.name);
  return <FormDialog title={t("teams.dialog.renameTitle")} action={t("teams.dialog.saveName")} disabled={!name.trim() || name.trim() === department.name}
    submit={async () => { await api.rename(department.id, name); await reload(); }}>
    <label className="crew-field">{t("teams.dialog.name")}<input value={name} maxLength={MAX_DEPARTMENT_NAME} required autoFocus onChange={(event) => setName(event.target.value)} /></label>
  </FormDialog>;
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
  return <FormDialog title={t("teams.dialog.moveTitle", { name: bot.name })} action={t("teams.dialog.moveBot")} disabled={choice === "new" ? !name.trim() : choice === (from?.id ?? "")}
    submit={async () => {
      if (choice === "new") await api.create(name, [bot.id]);
      else if (choice === "") await api.release([bot.id]);
      else await api.moveBots(choice, [bot.id]);
      await reload();
    }}>
    <RadioGroup label={t("teams.dept.title")} value={choice} onChange={setChoice} options={[
      ...list.map((entry) => ({ value: entry.id, label: entry.name })),
      { value: "", label: t("teams.dialog.noDepartment") }, { value: "new", label: t("teams.dialog.newDepartment") },
    ]} />
    {choice === "new" && <label className="crew-field">{t("teams.dialog.name")}<input value={name} maxLength={MAX_DEPARTMENT_NAME} autoFocus onChange={(event) => setName(event.target.value)} /></label>}
  </FormDialog>;
}

/** The other departments a bot is also in charge of, besides its own (N-910). */
function AlsoLeads({ list, bot }: { list: Department[]; bot: CrewBot }) {
  const t = useT();
  const others = list.filter((entry) => !entry.botIds.includes(bot.id));
  const [chosen, setChosen] = useState(() => new Set(others.filter((entry) => entry.alsoLedBy?.includes(bot.id)).map((entry) => entry.id)));
  const toggle = (id: string, on: boolean) => setChosen((current) => { const next = new Set(current); if (on) next.add(id); else next.delete(id); return next; });
  return <FormDialog title={t("chatActions.alsoLeadsTitle", { name: bot.name })} action={t("chatActions.alsoLeadsSave")}
    submit={async () => { await api.setAlsoLeads(bot.id, [...chosen]); await reload(); }}>
    <div className="flex flex-col gap-2" role="group" aria-label={t("chatActions.alsoLeadsTitle", { name: bot.name })}>
      {others.map((entry) => <Checkbox key={entry.id} label={entry.name} checked={chosen.has(entry.id)} onChange={(event) => toggle(entry.id, event.target.checked)} />)}
    </div>
  </FormDialog>;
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
  const t = useT();
  const defaultModel = view.state.models.find((model) => model.id === "experiential-large")?.id ?? view.state.models[0]?.id ?? "";
  const { defaults } = department;
  const applies = !!(defaults.model || defaults.instructions || defaults.approval || defaults.connectors?.length);
  return <BotEditor bot={null} models={view.state.models} promotionStatus={view.state.promotionStatus} defaultModel={defaults.model ?? defaultModel}
    {...applies ? { note: t("roster.dept.defaultsApplied", { department: department.name }) } : {}}
    close={() => openDialog(null)} saved={(bot) => void (async () => {
      openDialog(null);
      try {
        await api.moveBots(department.id, [bot.id]);
        if (defaults.instructions && !bot.personality.trim()) {
          await window.desktop.crew.saveBot(bot.id, { name: bot.name, role: bot.role, personality: defaults.instructions, model: bot.model, color: bot.color });
        }
        // The department's approval level and apps layer on the app's new bot defaults.
        if (defaults.approval) await window.desktop.crew.patchBot(bot.id, { settings: { approval: { level: defaults.approval, allowlist: bot.settings.approval.allowlist } } });
        if (defaults.connectors?.length) await window.desktop.crew.setConnectors(bot.id, defaults.connectors);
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
    case "also-leads": return bot ? <AlsoLeads list={list} bot={bot} /> : null;
    case "confirm-move": {
      const to = list.find((entry) => entry.id === dialog.to);
      return bot && to ? <ConfirmMove bot={bot} to={to} announce={announce} view={view} /> : null;
    }
  }
}
