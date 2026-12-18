/**
 * The saved-workflows page (an overlay over the window), its rows with Run and a menu (Rename,
 * Copy command, Delete), the "run with inputs" form, the sidebar row, the bot's profile tab and
 * the setting.
 */
import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { Button, EmptyState, IconButton, Select, type MenuEntry } from "../../ui/index.js";
import { fieldClass, MoreMenu, Switch, ToolRow } from "../automations/ui.js";
import { ArrowLeft, ChevronRight, Play, Workflow as WorkflowIcon } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import { LIMITS, type WorkflowSummary } from "../../../main/crew/workflows/types.js";
import { WORKFLOW_NAME } from "../../../main/crew/workflows/format.js";
import type { CrewView } from "../slots/types.js";
import { runCommand } from "./command.js";
import { api, closePage, openPage, problemText, showToast, usePage, useToastBridge, useWorkflows } from "./store.js";
import { useT } from "../locales/use-locale.js";
import { LinkButton, stepsText } from "./ui.js";

/** The bot a run goes to: the one that made it, else the first visible bot. */
export function runnerBot(view: CrewView, item: WorkflowSummary): CrewBot | undefined {
  return view.roster.bots.find((bot) => bot.id === item.madeBy?.botId) ?? view.roster.bots.find((bot) => !bot.hidden) ?? view.roster.bots[0];
}
async function send(view: CrewView, bot: CrewBot, text: string) {
  const chat = { kind: "bot" as const, id: bot.id };
  await window.desktop.crew.send(chat, text);
  view.select(chat);
  closePage();
}

/** "Run with": the workflow's inputs prefilled with their saved values, and which bot runs it. */
function RunForm({ item, view, done }: { item: WorkflowSummary; view: CrewView; done: () => void }) {
  const t = useT();
  const [values, setValues] = useState<Record<string, string>>(() => Object.fromEntries(item.inputs.map((input) => [input.name, input.default ?? ""])));
  const [botId, setBotId] = useState(runnerBot(view, item)?.id ?? "");
  const [problem, setProblem] = useState("");
  async function submit(event: FormEvent) {
    event.preventDefault();
    const bot = view.roster.bots.find((entry) => entry.id === botId);
    if (!bot) { setProblem(t("automations.workflows.chooseBot")); return; }
    try { await send(view, bot, runCommand(item.name, values)); done(); } catch (error) { setProblem(problemText(error)); }
  }
  return <form className="ms-3 mb-2 flex flex-col gap-2 border-t border-line pt-3" onSubmit={(event) => void submit(event)}
    onKeyDown={(event) => { if (event.key === "Escape") { event.stopPropagation(); done(); } }}>
    <p className="text-xs font-semibold">{t("automations.workflows.runWith")}</p>
    {item.inputs.map((input) => <label key={input.name} className="flex items-center gap-2 text-xs">
      <span className="w-28 shrink-0 truncate text-muted" title={input.description}>{input.name}</span>
      <input className={fieldClass} value={values[input.name] ?? ""} maxLength={LIMITS.inputValue}
        autoFocus={input === item.inputs[0]} onChange={(event) => setValues({ ...values, [input.name]: event.target.value })} />
    </label>)}
    <div className="flex items-center gap-2">
      <Select label={t("automations.workflows.bot")} value={botId} onChange={setBotId} options={view.roster.bots.map((bot) => ({ value: bot.id, label: bot.name }))} />
      <span className="ms-auto" />
      <Button size="sm" onClick={done}>{t("common.cancel")}</Button>
      <Button size="sm" type="submit" variant="primary">{t("automations.runNow")}</Button>
    </div>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </form>;
}

/** One saved workflow: a 52px row with its summary, "2 steps · Made by Nova", Run and a "…" menu. */
function Row({ item, view, runOpen }: { item: WorkflowSummary; view: CrewView; runOpen: boolean }) {
  const t = useT();
  const [renaming, setRenaming] = useState(false);
  const [name, setName] = useState(item.name);
  const [running, setRunning] = useState(runOpen);
  const [problem, setProblem] = useState("");
  const bot = runnerBot(view, item);
  async function commitRename() {
    setRenaming(false);
    const next = name.trim();
    if (next === item.name) return;
    if (!WORKFLOW_NAME.test(next)) { setProblem(t("automations.workflows.nameRule")); setName(item.name); return; }
    try { const result = await api.rename(item.name, next, item.sha); showToast(t("automations.workflows.renamed", { name: result.name }), result.undo); }
    catch (error) { setProblem(t("automations.workflows.couldntRename", { name: item.name, problem: problemText(error) })); setName(item.name); }
  }
  async function remove() {
    try { const result = await api.remove(item.name, item.sha); showToast(t("automations.workflows.removedName", { name: item.name }), result.undo); }
    catch (error) { setProblem(problemText(error)); }
  }
  const renameKeys = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Enter") { event.preventDefault(); void commitRename(); }
    if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); setName(item.name); setRenaming(false); }
  };
  async function run() {
    if (item.inputs.length) { setRunning(!running); return; }
    if (!bot) { setProblem(t("automations.workflows.addBotFirst")); return; }
    try { await send(view, bot, runCommand(item.name, {})); } catch (error) { setProblem(problemText(error)); }
  }
  const menu: MenuEntry[] = [
    { id: "rename", label: t("automations.workflows.rename"), run: () => setRenaming(true) },
    { id: "copy", label: t("automations.workflows.copyCommand"), hint: `/${item.name}`, run: () => void navigator.clipboard.writeText(`/${item.name}`).catch(() => undefined) },
    { kind: "separator", id: "danger" },
    { id: "delete", label: t("automations.delete"), danger: true, run: () => void remove() },
  ];
  return <li className="flex flex-col">
    <div className="flex min-h-[52px] items-center gap-3 rounded-[6px] px-3 py-2 hover:bg-hover">
      <div className="min-w-0 flex-1">
        <p className="truncate text-[13px] font-medium leading-[18px]" title={item.summary}>{item.summary}</p>
        {renaming ? <input autoFocus aria-label={t("automations.editor.name")} className={`${fieldClass} mt-0.5 h-6! font-mono text-[12px]!`} value={name} maxLength={LIMITS.nameLength}
          onChange={(event) => setName(event.target.value.toLowerCase().replace(/[^a-z0-9-]/g, "-"))} onKeyDown={renameKeys} onBlur={() => void commitRename()} />
          : <p className="truncate text-xs text-muted">{stepsText(item.steps)}{item.madeBy ? ` · ${t("automations.workflows.madeBy", { name: item.madeBy.name })}` : ""}</p>}
      </div>
      <Button size="sm" icon={<Play size={13} />} aria-expanded={item.inputs.length ? running : undefined} onClick={() => void run()}>{t("automations.workflows.run")}</Button>
      <MoreMenu label={t("automations.workflows.moreFor", { name: item.name })} entries={menu} />
    </div>
    {problem && <p role="alert" className="px-3 pb-2 text-xs text-danger">{problem}</p>}
    {running && item.inputs.length > 0 && <RunForm item={item} view={view} done={() => setRunning(false)} />}
  </li>;
}

export function SavedPage({ view }: { view: CrewView }) {
  const t = useT();
  const { list, error, reload } = useWorkflows();
  const state = usePage();
  const back = useRef<HTMLButtonElement>(null);
  useEffect(() => { back.current?.focus(); void reload(); }, [reload]);
  useEffect(() => {
    const key = (event: globalThis.KeyboardEvent) => { if (event.key === "Escape" && !event.defaultPrevented && !document.querySelector("dialog[open]")) closePage(); };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  return <div role="region" aria-label={t("automations.workflows.savedWorkflows")} className="fixed inset-0 z-40 flex flex-col bg-surface text-ink">
    <header className="flex shrink-0 items-center gap-2 border-b border-line px-5 py-3">
      <IconButton ref={back} className="-ms-1.5" label={t("common.back")} title={t("automations.page.backEsc")} icon={<ArrowLeft size={18} className="rtl:-scale-x-100" />} onClick={closePage} />
      <h1 className="min-w-0 truncate text-[17px] font-semibold tracking-[-0.02em]">{t("automations.workflows.savedWorkflows")}</h1>
    </header>
    <div className="min-h-0 flex-1 overflow-auto px-5 py-4">
      <div className="mx-auto max-w-[45rem]">
      {error && !list ? <div className="pt-[14vh]"><EmptyState layout="page" action={<Button size="sm" onClick={() => void reload()}>{t("automations.workflows.tryAgain")}</Button>}>{t("automations.workflows.loadFailed")}</EmptyState></div>
        : !list ? <EmptyState layout="page">{t("autoChat.loading")}</EmptyState>
        : !list.length ? <div className="pt-[14vh]"><EmptyState layout="page" icon={<WorkflowIcon size={20} />}>{t("automations.workflows.emptyTitle")}</EmptyState></div>
        : <ul className="flex flex-col">{list.map((item) => <Row key={`${item.name}:${item.sha}`} item={item} view={view} runOpen={state.run === item.name} />)}</ul>}
      </div>
    </div>
  </div>;
}

export function Overlay({ view }: { view: CrewView }) {
  const { open } = usePage();
  useToastBridge();
  return open ? <SavedPage view={view} /> : null;
}

/** The second row of the sidebar's Tools group (under Automations). */
export function SidebarEntry() {
  const t = useT();
  const { list, offer } = useWorkflows();
  const { open } = usePage();
  if (!offer) return null;
  return <div className="mt-0.5">
    <ToolRow icon={<WorkflowIcon size={16} />} label={t("automations.workflows.savedWorkflows")} current={open} onClick={() => openPage()}
      meta={list && list.length > 0 ? t("automations.workflows.count", { count: list.length }) : null} />
  </div>;
}

/** A bot's panel: every saved workflow (all bots share them), its steps on click, Run here, Delete with Undo. */
export function ProfileTab({ bot, view }: { bot: CrewBot | undefined; view: CrewView }) {
  const t = useT();
  const { list } = useWorkflows();
  const [open, setOpen] = useState<string | null>(null);
  const [steps, setSteps] = useState<string[]>([]);
  if (!list) return <p className="text-xs text-muted">{t("autoChat.loading")}</p>;
  if (!list.length) return <p className="text-xs text-muted">{t("automations.workflows.noneSaved")}</p>;
  const toggle = (name: string) => {
    if (open === name) { setOpen(null); return; }
    setOpen(name);
    setSteps([]);
    void api.read(name).then((value) => setSteps(value?.workflow.steps.map((step) => step.label) ?? []), () => setSteps([]));
  };
  const ordered = [...list].sort((a, b) => Number(b.madeBy?.botId === bot?.id) - Number(a.madeBy?.botId === bot?.id));
  return <section>
    <h3>{t("automations.workflows.savedWorkflows")}</h3>
    {ordered.map((item) => <div key={item.name} className="py-1">
      <div className="flex items-center gap-2">
        <button type="button" className="flex min-w-0 flex-1 items-center gap-2 rounded-[6px] py-1 text-start hover:bg-hover" aria-expanded={open === item.name} onClick={() => toggle(item.name)}>
          <ChevronRight size={13} className={`shrink-0 text-muted transition-transform rtl:-scale-x-100 ${open === item.name ? "rotate-90" : ""}`} />
          <span className="min-w-0 flex-1"><span className="block truncate text-[13px] font-medium">{item.summary}</span><span className="block truncate text-xs text-muted">{stepsText(item.steps)}</span></span>
        </button>
        <IconButton label={t("automations.workflows.runName", { name: item.name })} title={t("automations.workflows.run")} icon={<Play size={13} />}
          onClick={() => { if (item.inputs.length) openPage(item.name); else if (bot) void send(view, bot, runCommand(item.name, {})).catch((error) => view.report(problemText(error))); }} />
        <LinkButton tone="danger" label={t("automations.workflows.deleteName", { name: item.name })} onClick={() => void api.remove(item.name, item.sha).then((result) => showToast(t("automations.workflows.removedName", { name: item.name }), result.undo), (error) => view.report(problemText(error)))}>{t("automations.delete")}</LinkButton>
      </div>
      {open === item.name && <ol className="ms-6 list-decimal ps-4 text-xs text-ink-soft">{steps.map((line, index) => <li key={index} className="py-0.5">{line}</li>)}</ol>}
    </div>)}
  </section>;
}

/** Settings: whether finished runs offer to be saved (and bots see and run saved workflows). */
export function SettingsSection() {
  const t = useT();
  const { offer } = useWorkflows();
  const [problem, setProblem] = useState("");
  return <div className="flex flex-col gap-1">
    <label className="flex items-center justify-between gap-3 text-[13px]"><span>{t("automations.workflows.offer")}</span>
      <Switch checked={offer} label={t("automations.workflows.offer")} onChange={(on) => void api.setSettings({ offer: on }).catch((error) => setProblem(problemText(error)))} /></label>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}
