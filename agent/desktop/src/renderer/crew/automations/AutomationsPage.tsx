/** The Automations page: a full-window view over the app with List, Calendar and Runs. */
import { useEffect, useRef, useState } from "react";
import { ArrowLeft, Plus, Search, X } from "lucide-react";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { AutomationEditor } from "./AutomationEditor.js";
import { AutomationList, RunsView } from "./AutomationList.js";
import { AutomationPanel } from "./AutomationPanel.js";
import { CalendarView } from "./CalendarView.js";
import { NewAutomation } from "./NewAutomation.js";
import { HealthDialog, LowCredits, StorageDialog } from "./PageExtras.js";
import { filterAutomations, problemText } from "./logic.js";
import { act, api, closePage, setPage, showToast, useAutomations, usePage, type PageView } from "./store.js";
import { ChatSelect, LinkButton, MoreMenu, Segmented } from "./ui.js";
import { Button, IconButton, type MenuEntry } from "../../ui/index.js";

const VIEWS: readonly PageView[] = ["list", "calendar", "runs"];

export function AutomationsPage({ view }: { view: CrewView }) {
  const t = useT();
  const state = usePage();
  const { snapshot, loading, error } = useAutomations();
  const [hint, setHint] = useState("");
  const [health, setHealth] = useState(false);
  const [storage, setStorage] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || document.querySelector("dialog[open]")) return;
      event.preventDefault();
      if (state.panel) setPage({ panel: null }); else closePage();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [state.panel]);
  useEffect(() => { root.current?.focus(); }, []);

  const readOnly = !!snapshot?.problem;
  const entries = snapshot ? filterAutomations(snapshot.automations, { query: state.query, chat: state.filter }, view.roster) : [];
  const panelEntry = snapshot?.automations.find((entry) => entry.id === state.panel);
  const editing = state.editing;
  const editEntry = editing?.kind === "editor" && editing.id ? snapshot?.automations.find((entry) => entry.id === editing.id) ?? null : null;
  const switchable = entries.filter((entry) => !entry.needs);
  const anyOn = switchable.some((entry) => entry.enabled);
  const report = (failure: unknown) => view.report(problemText(failure));

  async function pauseAll() {
    const ids = switchable.filter((entry) => entry.enabled).map((entry) => entry.id);
    await act(() => api.setAllEnabled(ids, false));
    setPage({ pausedByAll: ids });
    showToast(t("automations.page.paused", { count: ids.length }), () => act(() => api.setAllEnabled(ids, true)));
  }
  async function resumeAll() {
    const remembered = new Set(state.pausedByAll);
    const off = switchable.filter((entry) => !entry.enabled);
    const ids = (off.some((entry) => remembered.has(entry.id)) ? off.filter((entry) => remembered.has(entry.id)) : off).map((entry) => entry.id);
    await act(() => api.setAllEnabled(ids, true));
    setPage({ pausedByAll: [] });
    showToast(t("automations.page.resumed", { count: ids.length }), () => act(() => api.setAllEnabled(ids, false)));
  }
  const setting = (change: Parameters<typeof api.setSettings>[0]) => void act(() => api.setSettings(change)).catch(report);

  // List and Runs sit in one centered 45rem column; the notes line up with it.
  const column = state.view === "calendar" ? "w-full" : "mx-auto w-full max-w-[calc(45rem+2.5rem)]";
  const pageMenu: MenuEntry[] = [
    { id: "health", label: t("automations.page.health"), run: () => setHealth(true) },
    ...(snapshot ? [{ id: "storage", label: t("automations.extras.storage"), run: () => setStorage(true) }] : []),
    ...(state.view === "list" ? [{ id: "group", label: t("automations.page.groupByBot"), checked: state.grouped, run: () => setPage({ grouped: !state.grouped }) }] : []),
    ...(snapshot ? [{ kind: "separator" as const, id: "settings" },
      { id: "awake", label: t("automations.page.keepAwakeLabel"), hint: t("automations.page.keepAwakeTitle"), checked: snapshot.settings.keepAwake, disabled: readOnly, run: () => setting({ keepAwake: !snapshot.settings.keepAwake }) },
      { id: "notify", label: t("automations.page.notifyLabel"), hint: t("automations.page.notifyTitle"), checked: snapshot.settings.notify, disabled: readOnly, run: () => setting({ notify: !snapshot.settings.notify }) }] : []),
    ...(state.view === "list" && switchable.length >= 2 ? [{ kind: "separator" as const, id: "all" },
      { id: "pause-all", label: t(anyOn ? "automations.page.pauseAll" : "automations.page.resumeAll"), disabled: readOnly, run: () => void (anyOn ? pauseAll() : resumeAll()).catch(report) }] : []),
  ];

  return <div ref={root} tabIndex={-1} role="region" aria-label={t("automations.title")} className="fixed inset-0 z-40 flex flex-col bg-surface text-ink outline-none">
    {/* One header row: back, title, search and the bot filter, then the view, the page menu and New. */}
    <header className="flex shrink-0 items-center gap-2 border-b border-line px-5 py-3">
      <IconButton className="-ms-1.5" label={t("common.back")} title={t("automations.page.backEsc")} icon={<ArrowLeft size={18} className="rtl:-scale-x-100" />} onClick={closePage} />
      <h1 className="shrink-0 truncate text-[17px] font-semibold tracking-[-0.02em] me-2">{t("automations.title")}</h1>
      <label className="flex h-8 w-[min(220px,24vw)] min-w-[96px] items-center gap-2 rounded-[6px] border border-line-strong bg-surface px-2 text-muted focus-within:border-line-focus">
        <Search size={14} className="shrink-0" /><input value={state.query} onChange={(event) => setPage({ query: event.target.value })} placeholder={t("automations.page.search")} aria-label={t("automations.page.searchAria")} className="min-w-0 flex-1 bg-transparent text-[13px] text-ink outline-none" />
        {state.query && <button type="button" aria-label={t("automations.page.clearSearch")} onClick={() => setPage({ query: "" })}><X size={13} /></button>}
      </label>
      <span className="min-w-0 shrink"><ChatSelect variant="chip" roster={view.roster} label={t("automations.page.botOrChannel")} value={state.filter} all={t("automations.page.allChats")} onChange={(chat) => setPage({ filter: chat })} /></span>
      <span className="ms-auto" />
      <Segmented label={t("automations.page.view")} value={state.view} options={VIEWS.map((value) => ({ value, label: t(`automations.page.${value}`) }))} onChange={(value) => setPage({ view: value, runsOf: value === "runs" ? state.runsOf : null })} />
      <MoreMenu label={t("automations.more")} entries={pageMenu} />
      <Button size="sm" variant="primary" icon={<Plus size={15} />} disabled={readOnly} onClick={() => setPage({ editing: { kind: "new", chat: state.filter ?? undefined } })}>{t("automations.page.new")}</Button>
    </header>
    {snapshot && <div className={`shrink-0 px-5 text-xs empty:hidden ${column}`}><LowCredits entries={snapshot.automations} now={snapshot.now} readOnly={readOnly} /></div>}
    {(snapshot?.problem || error || snapshot?.missed || hint) && <div className={`flex shrink-0 flex-col gap-1 px-5 pb-2 text-xs ${column}`}>
      {snapshot?.problem && <p role="alert" className="text-danger">{t("automations.page.changesOff", { problem: snapshot.problem })}</p>}
      {error && <p role="alert" className="text-danger">{error}</p>}
      {!!snapshot?.missed && <p className="flex items-center gap-2 text-muted">{t("automations.page.missed", { count: snapshot.missed })}
        <LinkButton onClick={() => void act(() => api.dismissMissed()).catch(report)}>{t("autoChat.dismiss")}</LinkButton></p>}
      {hint && <p role="status" className="flex items-center gap-2">{hint}<LinkButton onClick={() => setHint("")}>{t("autoChat.dismiss")}</LinkButton></p>}
    </div>}
    <div className="relative flex min-h-0 flex-1">
      {!snapshot ? <p className="m-auto text-xs text-muted">{t(loading ? "automations.page.loading" : "automations.page.unavailable")}</p>
        : state.view === "calendar" ? <CalendarView view={view} snapshot={snapshot} entries={entries} filter={state.filter} />
        : <div className="min-h-0 min-w-0 flex-1 overflow-y-auto px-5 py-3"><div className="mx-auto max-w-[45rem]">
          {state.view === "list"
            ? <AutomationList entries={entries} snapshot={snapshot} view={view} grouped={state.grouped} panel={state.panel} readOnly={readOnly} filtered={!!state.query || !!state.filter} hint={setHint} />
            : <RunsView snapshot={snapshot} view={view} runsOf={state.runsOf} query={state.query} />}
        </div></div>}
      {snapshot && panelEntry && <AutomationPanel key={panelEntry.id} entry={panelEntry} snapshot={snapshot} view={view} readOnly={readOnly} />}
    </div>
    {storage && snapshot && <StorageDialog close={() => setStorage(false)} snapshot={snapshot} view={view} readOnly={readOnly} />}
    {health && <HealthDialog close={() => setHealth(false)} open={(id) => setPage({ panel: id, view: "list" })} />}
    {editing?.kind === "new" && <NewAutomation view={view} preset={editing.chat} text={editing.text} />}
    {editing?.kind === "editor" && snapshot && (editing.id === null || editEntry) && <AutomationEditor key={editing.id ?? "new"} automation={editEntry} preset={editing.preset}
      roster={view.roster} viewerZone={snapshot.timeZone} now={snapshot.now} close={() => setPage({ editing: null })} />}
  </div>;
}
