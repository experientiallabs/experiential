/** The Automations page in the Workspace frame, with List, Calendar and Runs. */
import { useEffect, useState } from "react";
import { Plus, Search, X } from "lucide-react";
import { useT } from "../locales/use-locale.js";
import type { CrewView } from "../slots/types.js";
import { AutomationEditor } from "./AutomationEditor.js";
import { AutomationList, RunStatusFilter, RunsView, type StatusFilter } from "./AutomationList.js";
import { AutomationPanel } from "./AutomationPanel.js";
import { CalendarView } from "./CalendarView.js";
import { NewAutomation } from "./NewAutomation.js";
import { HealthDialog, LowCredits, StorageDialog } from "./PageExtras.js";
import { PendingSection } from "./Pending.js";
import { filterAutomations, problemText } from "./logic.js";
import { act, api, closePage, setPage, showToast, useAutomations, usePage, type PageView } from "./store.js";
import { ChatSelect, LinkButton, MoreMenu, Segmented } from "./ui.js";
import { Button, Select, type MenuEntry } from "../../ui/index.js";
import { useDepartments } from "../features/departments/store.js";
import { PageShell } from "../workspace/PageShell.js";

const VIEWS: readonly PageView[] = ["list", "calendar", "runs"];

export function AutomationsPage({ view }: { view: CrewView }) {
  const t = useT();
  const state = usePage();
  const { snapshot, loading, error } = useAutomations();
  const [hint, setHint] = useState("");
  const [health, setHealth] = useState(false);
  const [storage, setStorage] = useState(false);
  const [runStatus, setRunStatus] = useState<StatusFilter>("all");
  // Escape closes the open automation's panel first; the frame closes the page after that.
  useEffect(() => {
    if (!state.panel) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || document.querySelector("dialog[open], [data-ui-menu]")) return;
      event.preventDefault(); setPage({ panel: null });
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [state.panel]);

  const readOnly = !!snapshot?.problem;
  const departments = useDepartments().list;
  const department = departments.length > 1 ? departments.find((entry) => entry.id === state.department) : undefined;
  const entries = snapshot ? filterAutomations(snapshot.automations, { query: state.query, chat: state.filter }, view.roster)
    .filter((entry) => !department || department.botIds.includes(entry.chat.kind === "bot" ? entry.chat.id : view.roster.channels.find((channel) => channel.id === entry.chat.id)?.leadId ?? "")) : [];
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

  // List and Runs sit in one 720px column at the page's content gutter, so the detail panel opening at the end never moves it (N17).
  const column = state.view === "calendar" ? "w-full" : "w-full max-w-[calc(720px+3rem)]";
  const pageMenu: MenuEntry[] = [
    { id: "health", label: t("automations.page.health"), run: () => setHealth(true) },
    ...(snapshot ? [{ id: "storage", label: t("automations.extras.storage"), run: () => setStorage(true) }] : []),
    ...(state.view === "list" ? [{ id: "group", label: t("automations.page.groupByBot"), checked: state.grouped, run: () => setPage({ grouped: !state.grouped }) }] : []),
    ...(snapshot ? [{ kind: "separator" as const, id: "settings" },
      { id: "awake", label: t("automations.page.keepAwakeLabel"), hint: t(snapshot.settings.keepAwake && snapshot.onBattery ? "automations.page.keepAwakeBattery" : "automations.page.keepAwakeTitle"), checked: snapshot.settings.keepAwake, disabled: readOnly, run: () => setting({ keepAwake: !snapshot.settings.keepAwake }) },
      { id: "notify", label: t("automations.page.notifyLabel"), hint: t("automations.page.notifyTitle"), checked: snapshot.settings.notify, disabled: readOnly, run: () => setting({ notify: !snapshot.settings.notify }) }] : []),
    ...(state.view === "list" && switchable.length >= 2 ? [{ kind: "separator" as const, id: "all" },
      { id: "pause-all", label: t(anyOn ? "automations.page.pauseAll" : "automations.page.resumeAll"), disabled: readOnly, run: () => void (anyOn ? pauseAll() : resumeAll()).catch(report) }] : []),
  ];

  const tools = <>
    <label className="crew-page-search"><Search size={14} className="shrink-0" aria-hidden="true" />
      <input type="search" value={state.query} onChange={(event) => setPage({ query: event.target.value })} placeholder={t("automations.page.search")} aria-label={t("automations.page.searchAria")} />
      {state.query && <button type="button" aria-label={t("automations.page.clearSearch")} onClick={() => setPage({ query: "" })}><X size={13} /></button>}
    </label>
    <ChatSelect variant="chip" roster={view.roster} label={t("automations.page.botOrChannel")} value={state.filter} all={t("automations.page.allChats")} onChange={(chat) => setPage({ filter: chat })} />
    {departments.length > 1 && <Select variant="chip" label={t("automations.page.department")} value={department?.id ?? ""} onChange={(id) => setPage({ department: id || null })}
      options={[{ value: "", label: t("automations.page.allDepartments") }, ...departments.map((entry) => ({ value: entry.id, label: entry.name }))]} />}
    {state.view === "runs" && <RunStatusFilter status={runStatus} setStatus={setRunStatus} />}
  </>;
  const actions = <>
    <Segmented label={t("automations.page.view")} value={state.view} options={VIEWS.map((value) => ({ value, label: t(`automations.page.${value}`) }))} onChange={(value) => setPage({ view: value, runsOf: value === "runs" ? state.runsOf : null })} />
    <MoreMenu label={t("automations.more")} entries={pageMenu} />
    <Button size="sm" variant="primary" icon={<Plus size={14} />} disabled={readOnly} onClick={() => setPage({ editing: { kind: "new", chat: state.filter ?? undefined } })}>{t("automations.page.new")}</Button>
  </>;
  return <PageShell title={t("automations.title")} tools={tools} actions={actions} width="full" scroll={false} close={closePage} chat={view.selected} layered={!!state.panel}>
    {snapshot && <div className={`shrink-0 px-6 text-xs empty:hidden ${column}`}><LowCredits entries={snapshot.automations} now={snapshot.now} readOnly={readOnly} /></div>}
    {(snapshot?.problem || error || snapshot?.missed || hint) && <div className={`flex shrink-0 flex-col gap-1 px-6 pt-3 text-xs ${column}`}>
      {snapshot?.problem && <p role="alert" className="text-danger">{t("automations.page.changesOff", { problem: snapshot.problem })}</p>}
      {error && <p role="alert" className="text-danger">{error}</p>}
      {!!snapshot?.missed && <p className="flex items-center gap-2 text-muted">{t("automations.page.missed", { count: snapshot.missed })}
        <LinkButton onClick={() => void act(() => api.dismissMissed()).catch(report)}>{t("autoChat.dismiss")}</LinkButton></p>}
      {hint && <p role="status" className="flex items-center gap-2">{hint}<LinkButton onClick={() => setHint("")}>{t("autoChat.dismiss")}</LinkButton></p>}
    </div>}
    <div className="relative flex min-h-0 flex-1">
      {!snapshot ? <p className="m-auto text-xs text-muted">{t(loading ? "automations.page.loading" : "automations.page.unavailable")}</p>
        : state.view === "calendar" ? <CalendarView view={view} snapshot={snapshot} entries={entries} filter={state.filter} />
        : <div className="min-h-0 min-w-0 flex-1 overflow-y-auto px-6 pb-8 pt-4 [scrollbar-gutter:stable]"><div className="max-w-[720px]">
          {state.view === "list"
            ? <><AutomationList entries={entries} snapshot={snapshot} view={view} grouped={state.grouped} panel={state.panel} readOnly={readOnly} filtered={!!state.query || !!state.filter} hint={setHint} />
              {/* U4: a bot's page (its panel's Automations entry) also shows its pending check-backs and waits. */}
              {state.filter && <PendingSection chat={state.filter} view={view} snapshot={snapshot} page />}</>
            : <RunsView snapshot={snapshot} view={view} runsOf={state.runsOf} query={state.query} status={runStatus} chat={state.filter} />}
        </div></div>}
      {snapshot && panelEntry && <AutomationPanel key={panelEntry.id} entry={panelEntry} snapshot={snapshot} view={view} readOnly={readOnly} />}
    </div>
    {storage && snapshot && <StorageDialog close={() => setStorage(false)} snapshot={snapshot} view={view} readOnly={readOnly} />}
    {health && <HealthDialog close={() => setHealth(false)} open={(id) => setPage({ panel: id, view: "list" })} />}
    {editing?.kind === "new" && <NewAutomation view={view} preset={editing.chat} text={editing.text} />}
    {editing?.kind === "editor" && snapshot && (editing.id === null || editEntry) && <AutomationEditor key={editing.id ?? "new"} automation={editEntry} preset={editing.preset}
      roster={view.roster} viewerZone={snapshot.timeZone} now={snapshot.now} close={() => setPage({ editing: null })} models={view.state.models} promotionStatus={view.state.promotionStatus} />}
  </PageShell>;
}
