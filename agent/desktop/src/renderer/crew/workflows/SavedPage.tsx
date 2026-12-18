/**
 * The saved-workflows page (an overlay over the window), its cards with Rename, Delete and Run,
 * the "run with inputs" form, the undo toast, the sidebar row, the bot's profile tab and the
 * setting.
 */
import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { ArrowLeft, ChevronRight, MoreHorizontal, Play, Workflow as WorkflowIcon } from "lucide-react";
import type { CrewBot } from "../../../shared.js";
import { LIMITS, type WorkflowSummary } from "../../../main/crew/workflows/types.js";
import { WORKFLOW_NAME } from "../../../main/crew/workflows/format.js";
import type { CrewView } from "../slots/types.js";
import { runCommand } from "./command.js";
import { api, closePage, hideToast, openPage, problemText, showToast, usePage, useToast, useWorkflows } from "./store.js";
import { useT } from "../locales/use-locale.js";
import { LinkButton, Marks, stepsText } from "./ui.js";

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
const marksOf = (item: WorkflowSummary) => item.kinds.map((kind) => kind === "app" ? { kind, app: item.apps[0] ?? "" } : { kind });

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
  return <form className="mt-3 flex flex-col gap-2 border-t border-line pt-3" onSubmit={(event) => void submit(event)}
    onKeyDown={(event) => { if (event.key === "Escape") { event.stopPropagation(); done(); } }}>
    <p className="text-xs font-semibold">{t("automations.workflows.runWith")}</p>
    {item.inputs.map((input) => <label key={input.name} className="flex items-center gap-2 text-xs">
      <span className="w-28 shrink-0 truncate font-mono text-muted" title={input.description}>{input.name}</span>
      <input className="min-w-0 flex-1 rounded-[6px] border border-line-strong bg-surface px-2 py-1.5 text-[13px] outline-none focus:border-line-focus" value={values[input.name] ?? ""} maxLength={LIMITS.inputValue}
        autoFocus={input === item.inputs[0]} onChange={(event) => setValues({ ...values, [input.name]: event.target.value })} />
    </label>)}
    <div className="flex items-center gap-2">
      <select aria-label={t("automations.workflows.bot")} value={botId} onChange={(event) => setBotId(event.target.value)} className="min-w-0 flex-1 rounded-[6px] border border-line-strong bg-surface px-2 py-1.5 text-xs">
        {view.roster.bots.map((bot) => <option key={bot.id} value={bot.id}>{bot.name}</option>)}
      </select>
      <button type="button" className="button px-3! py-1.5!" onClick={done}>{t("common.cancel")}</button>
      <button type="submit" className="button primary px-3! py-1.5!">{t("automations.runNow")}</button>
    </div>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </form>;
}

function Card({ item, view, runOpen }: { item: WorkflowSummary; view: CrewView; runOpen: boolean }) {
  const t = useT();
  const [menu, setMenu] = useState(false);
  const [renaming, setRenaming] = useState(false);
  const [name, setName] = useState(item.name);
  const [running, setRunning] = useState(runOpen);
  const [problem, setProblem] = useState("");
  const menuRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!menu) return;
    const away = (event: MouseEvent) => { if (!menuRef.current?.contains(event.target as Node)) setMenu(false); };
    window.addEventListener("mousedown", away);
    return () => window.removeEventListener("mousedown", away);
  }, [menu]);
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
    setMenu(false);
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
  return <article className="flex flex-col rounded-[10px] bg-surface-subtle p-4">
    <div className="flex items-start gap-3">
      <Marks marks={marksOf(item)} size={22} />
      <div className="min-w-0 flex-1">
        <p className="line-clamp-2 text-[13px] font-semibold leading-snug">{item.summary}</p>
        {renaming ? <input autoFocus aria-label={t("automations.editor.name")} className="mt-1 w-full rounded-[6px] border border-line-focus bg-surface px-1.5 py-0.5 font-mono text-[11px] outline-none" value={name} maxLength={LIMITS.nameLength}
          onChange={(event) => setName(event.target.value.toLowerCase().replace(/[^a-z0-9-]/g, "-"))} onKeyDown={renameKeys} onBlur={() => void commitRename()} />
          : <p className="mt-1 truncate font-mono text-[11px] text-muted">/{item.name}</p>}
      </div>
      <div ref={menuRef} className="relative">
        <button type="button" className="icon-button" aria-label={t("automations.workflows.moreFor", { name: item.name })} aria-haspopup="menu" aria-expanded={menu} onClick={() => setMenu(!menu)}><MoreHorizontal size={15} /></button>
        {menu && <div role="menu" className="crew-menu absolute! right-0 top-full mt-1" onKeyDown={(event) => { if (event.key === "Escape") { event.stopPropagation(); setMenu(false); } }}>
          <button role="menuitem" autoFocus onClick={() => { setMenu(false); setRenaming(true); }}>{t("automations.workflows.rename")}</button>
          <button role="menuitem" data-danger onClick={() => void remove()}>{t("automations.delete")}</button>
        </div>}
      </div>
    </div>
    <div className="mt-3 flex items-center gap-2">
      <span className="min-w-0 flex-1 truncate text-[11px] text-muted">{stepsText(item.steps)}{item.madeBy ? ` · ${t("automations.workflows.madeBy", { name: item.madeBy.name })}` : ""}</span>
      <button type="button" className="button px-3! py-1.5!" aria-expanded={item.inputs.length ? running : undefined} onClick={() => void run()}><Play size={13} />{t("automations.workflows.run")}</button>
    </div>
    {problem && <p role="alert" className="mt-2 text-xs text-danger">{problem}</p>}
    {running && item.inputs.length > 0 && <RunForm item={item} view={view} done={() => setRunning(false)} />}
  </article>;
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
    <header className="flex shrink-0 items-center gap-3 border-b border-line px-5 py-3">
      <button ref={back} type="button" className="icon-button -ml-2" aria-label={t("common.back")} title={t("automations.page.backEsc")} onClick={closePage}><ArrowLeft size={18} /></button>
      <h1 className="text-[17px] font-semibold tracking-[-0.02em]">{t("automations.workflows.savedWorkflows")}</h1>
    </header>
    <div className="min-h-0 flex-1 overflow-auto px-5 py-5">
      {error && !list ? <div className="mx-auto mt-24 flex flex-col items-center gap-3 text-center">
        <p className="text-sm">{t("automations.workflows.loadFailed")}</p>
        <button type="button" className="button" onClick={() => void reload()}>{t("automations.workflows.tryAgain")}</button>
      </div>
        : !list ? <p className="mt-24 text-center text-xs text-muted">{t("autoChat.loading")}</p>
        : !list.length ? <div className="mx-auto mt-24 flex max-w-sm flex-col items-center gap-2 text-center">
          <Marks marks={[{ kind: "shell" }, { kind: "file" }, { kind: "ai" }]} size={26} />
          <p className="mt-2 text-[15px] font-semibold">{t("automations.workflows.emptyTitle")}</p>
          <p className="text-xs text-muted">{t("automations.workflows.emptyHint")}</p>
        </div>
        : <div className="grid gap-3 [grid-template-columns:repeat(auto-fill,minmax(min(320px,100%),1fr))]">
          {list.map((item) => <Card key={`${item.name}:${item.sha}`} item={item} view={view} runOpen={state.run === item.name} />)}
        </div>}
    </div>
  </div>;
}

export function Toast() {
  const t = useT();
  const toast = useToast();
  if (!toast) return null;
  return <div role="status" className="fixed bottom-5 left-1/2 z-50 flex -translate-x-1/2 items-center gap-3 rounded-[10px] bg-ink px-4 py-2 text-xs text-on-ink shadow-lg">
    <span>{toast.text}</span>
    {toast.undo && <button type="button" className="rounded-[6px] px-1.5 py-0.5 font-semibold hover:opacity-80"
      onClick={() => { const undo = toast.undo!; hideToast(); void api.undo(undo).then((text) => showToast(text), (error) => showToast(problemText(error))); }}>{t("automations.undo")}</button>}
  </div>;
}

export function Overlay({ view }: { view: CrewView }) {
  const { open } = usePage();
  return <>{open && <SavedPage view={view} />}<Toast /></>;
}

export function SidebarEntry() {
  const t = useT();
  const { list, offer } = useWorkflows();
  const { open } = usePage();
  if (!offer) return null;
  return <div className="crew-section">
    <button type="button" className="crew-row" aria-current={open ? "page" : undefined} aria-label={t("automations.workflows.savedWorkflows")} onClick={() => openPage()}>
      <span className="grid size-[30px] shrink-0 place-items-center text-muted"><WorkflowIcon size={16} /></span>
      <span className="crew-row-copy"><strong>{t("automations.workflows.savedWorkflows")}</strong>{list && list.length > 0 && <span>{t("automations.workflows.count", { count: list.length })}</span>}</span>
    </button>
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
        <button type="button" className="flex min-w-0 flex-1 items-center gap-2 rounded-[6px] py-1 text-left hover:bg-hover" aria-expanded={open === item.name} onClick={() => toggle(item.name)}>
          <ChevronRight size={13} className={`shrink-0 text-muted transition-transform ${open === item.name ? "rotate-90" : ""}`} />
          <span className="min-w-0 flex-1"><span className="block truncate text-[13px] font-medium">{item.summary}</span><span className="block truncate font-mono text-[11px] text-muted">/{item.name}</span></span>
        </button>
        <button type="button" className="icon-button" aria-label={t("automations.workflows.runName", { name: item.name })} title={t("automations.workflows.run")}
          onClick={() => { if (item.inputs.length) openPage(item.name); else if (bot) void send(view, bot, runCommand(item.name, {})).catch((error) => view.report(problemText(error))); }}><Play size={13} /></button>
        <LinkButton tone="danger" label={t("automations.workflows.deleteName", { name: item.name })} onClick={() => void api.remove(item.name, item.sha).then((result) => showToast(t("automations.workflows.removedName", { name: item.name }), result.undo), (error) => view.report(problemText(error)))}>{t("automations.delete")}</LinkButton>
      </div>
      {open === item.name && <ol className="ml-6 list-decimal pl-4 text-xs text-ink-soft">{steps.map((line, index) => <li key={index} className="py-0.5">{line}</li>)}</ol>}
    </div>)}
  </section>;
}

/** Settings: whether finished runs offer to be saved (and bots see and run saved workflows). */
export function SettingsSection() {
  const t = useT();
  const { offer } = useWorkflows();
  const [problem, setProblem] = useState("");
  return <div className="flex flex-col gap-1">
    <label className="flex items-center gap-2 text-sm">
      <input type="checkbox" checked={offer} onChange={(event) => void api.setSettings({ offer: event.target.checked }).catch((error) => setProblem(problemText(error)))} />
      {t("automations.workflows.offer")}
    </label>
    {problem && <p role="alert" className="text-xs text-danger">{problem}</p>}
  </div>;
}
