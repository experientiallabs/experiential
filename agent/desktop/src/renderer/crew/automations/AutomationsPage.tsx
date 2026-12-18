/** The Automations page: a full-window view over the app with List, Calendar and Runs. */
import { useEffect, useRef, useState } from "react";
import { Activity, ArrowLeft, Plus, Search, X } from "lucide-react";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { AutomationEditor } from "./AutomationEditor.js";
import { AutomationList, RunsView } from "./AutomationList.js";
import { AutomationPanel } from "./AutomationPanel.js";
import { CalendarView } from "./CalendarView.js";
import { NewAutomation } from "./NewAutomation.js";
import { HealthDialog, LowCredits, StorageSection } from "./PageExtras.js";
import { filterAutomations, problemText } from "./logic.js";
import { act, api, closePage, setPage, showToast, useAutomations, usePage, type PageView } from "./store.js";
import { ChatSelect, LinkButton, Segmented, Switch } from "./ui.js";

const VIEWS: readonly PageView[] = ["list", "calendar", "runs"];

export function AutomationsPage({ view }: { view: CrewView }) {
  const t = useT();
  const state = usePage();
  const { snapshot, loading, error } = useAutomations();
  const [hint, setHint] = useState("");
  const [health, setHealth] = useState(false);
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

  return <div ref={root} tabIndex={-1} role="region" aria-label={t("automations.title")} className="fixed inset-0 z-40 flex flex-col bg-surface text-ink outline-none">
    <header className="flex shrink-0 items-center gap-3 border-b border-line px-5 py-3">
      <button type="button" className="icon-button -ms-2" aria-label={t("common.back")} title={t("automations.page.backEsc")} onClick={closePage}><ArrowLeft size={18} /></button>
      <h1 className="text-[17px] font-semibold tracking-[-0.02em]">{t("automations.title")}</h1>
      <span className="ms-auto" />
      <button type="button" className="button px-2.5! py-1.5!" onClick={() => setHealth(true)}><Activity size={14} />{t("automations.page.health")}</button>
      <Segmented label={t("automations.page.view")} value={state.view} options={VIEWS.map((value) => ({ value, label: t(`automations.page.${value}`) }))} onChange={(value) => setPage({ view: value, runsOf: value === "runs" ? state.runsOf : null })} />
      <button type="button" className="button primary px-3! py-2!" disabled={readOnly} onClick={() => setPage({ editing: { kind: "new", chat: state.filter ?? undefined } })}><Plus size={15} />{t("automations.page.new")}</button>
    </header>
    <div className="flex shrink-0 flex-wrap items-center gap-2 px-5 py-2">
      <label className="flex h-8 w-[min(260px,100%)] items-center gap-2 rounded-md border border-line-strong bg-surface px-2 text-muted focus-within:border-line-focus">
        <Search size={14} /><input value={state.query} onChange={(event) => setPage({ query: event.target.value })} placeholder={t("automations.page.search")} aria-label={t("automations.page.searchAria")} className="min-w-0 flex-1 bg-transparent text-xs text-ink outline-none" />
        {state.query && <button type="button" aria-label={t("automations.page.clearSearch")} onClick={() => setPage({ query: "" })}><X size={13} /></button>}
      </label>
      <ChatSelect roster={view.roster} label={t("automations.page.botOrChannel")} value={state.filter} all={t("automations.page.allChats")} onChange={(chat) => setPage({ filter: chat })} />
      {state.view === "list" && <label className="flex items-center gap-1.5 text-xs text-muted"><input type="checkbox" checked={state.grouped} onChange={(event) => setPage({ grouped: event.target.checked })} />{t("automations.page.groupByBot")}</label>}
      <span className="ms-auto" />
      {state.view === "list" && switchable.length >= 2 && <LinkButton disabled={readOnly} onClick={() => void (anyOn ? pauseAll() : resumeAll()).catch(report)}>{t(anyOn ? "automations.page.pauseAll" : "automations.page.resumeAll")}</LinkButton>}
      {snapshot && <>
        <label className="flex items-center gap-1.5 text-xs text-muted" title={t("automations.page.keepAwakeTitle")}>
          <Switch checked={snapshot.settings.keepAwake} label={t("automations.page.keepAwakeLabel")} disabled={readOnly} onChange={(on) => setting({ keepAwake: on })} />{t("automations.page.keepAwake")}</label>
        <label className="flex items-center gap-1.5 text-xs text-muted" title={t("automations.page.notifyTitle")}>
          <Switch checked={snapshot.settings.notify} label={t("automations.page.notifyLabel")} disabled={readOnly} onChange={(on) => setting({ notify: on })} />{t("automations.page.notify")}</label>
      </>}
    </div>
    {snapshot && <div className="shrink-0 px-5 text-xs empty:hidden"><LowCredits entries={snapshot.automations} now={snapshot.now} readOnly={readOnly} /></div>}
    {(snapshot?.problem || error || snapshot?.missed || hint) && <div className="flex shrink-0 flex-col gap-1 px-5 pb-2 text-xs">
      {snapshot?.problem && <p role="alert" className="text-danger">{t("automations.page.changesOff", { problem: snapshot.problem })}</p>}
      {error && <p role="alert" className="text-danger">{error}</p>}
      {!!snapshot?.missed && <p className="flex items-center gap-2 text-muted">{t("automations.page.missed", { count: snapshot.missed })}
        <LinkButton onClick={() => void act(() => api.dismissMissed()).catch(report)}>{t("autoChat.dismiss")}</LinkButton></p>}
      {hint && <p role="status" className="flex items-center gap-2">{hint}<LinkButton onClick={() => setHint("")}>{t("autoChat.dismiss")}</LinkButton></p>}
    </div>}
    <div className="relative flex min-h-0 flex-1">
      {!snapshot ? <p className="m-auto text-xs text-muted">{t(loading ? "automations.page.loading" : "automations.page.unavailable")}</p>
        : state.view === "calendar" ? <CalendarView view={view} snapshot={snapshot} entries={entries} filter={state.filter} />
        : <div className="min-h-0 min-w-0 flex-1 overflow-y-auto px-5 py-3"><div className="mx-auto max-w-[760px]">
          {state.view === "list"
            ? <><AutomationList entries={entries} snapshot={snapshot} view={view} grouped={state.grouped} panel={state.panel} readOnly={readOnly} filtered={!!state.query || !!state.filter} hint={setHint} />
              {!state.query && !state.filter && <StorageSection snapshot={snapshot} view={view} readOnly={readOnly} />}</>
            : <RunsView snapshot={snapshot} view={view} runsOf={state.runsOf} query={state.query} />}
        </div></div>}
      {snapshot && panelEntry && <AutomationPanel key={panelEntry.id} entry={panelEntry} snapshot={snapshot} view={view} readOnly={readOnly} />}
    </div>
    {health && <HealthDialog close={() => setHealth(false)} open={(id) => setPage({ panel: id, view: "list" })} />}
    {editing?.kind === "new" && <NewAutomation view={view} preset={editing.chat} text={editing.text} />}
    {editing?.kind === "editor" && snapshot && (editing.id === null || editEntry) && <AutomationEditor key={editing.id ?? "new"} automation={editEntry} preset={editing.preset}
      roster={view.roster} viewerZone={snapshot.timeZone} now={snapshot.now} close={() => setPage({ editing: null })} />}
  </div>;
}
