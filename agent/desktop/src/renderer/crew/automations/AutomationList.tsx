/** The List view: one row per automation (name, when and where), a Fix action when it needs the user, and a switch. */
import { useState } from "react";
import { TriangleAlert, Zap } from "lucide-react";
import type { AutomationsSnapshot, RunStatus } from "../../../main/crew/automations/types.js";
import type { CrewView } from "../slots/types.js";
import { t, useT } from "../locales/use-locale.js";
import { RunLine } from "./AutomationPanel.js";
import { GoalList } from "./Goals.js";
import { chatName, groupByChat, localTriggerPhrase, problemText, runStatusWord, sameChat, statusLine, statusOf, statusWord, type Entry } from "./logic.js";
import type { CrewChat } from "../../../shared.js";
import { act, api, closePage, forgetPausedByAll, setPage } from "./store.js";
import { LinkButton, Switch } from "./ui.js";
import { Button, EmptyState, Select } from "../../ui/index.js";

/** What the Fix button does for each reason; a reason the page cannot fix itself gets a hint line. */
function fix(entry: Entry, snapshot: AutomationsSnapshot, view: CrewView, hint: (text: string) => void) {
  switch (entry.needs?.reason) {
    case "sign-in": hint(t("automations.fix.signInHint")); return;
    case "credits": void window.desktop.openCredits().catch(() => hint(t("automations.fix.creditsFailed"))); return;
    case "timed-out": case "app-refused": void act(() => api.runNow(entry.id)).catch((error) => hint(problemText(error))); return;
    case "reconnect": hint(entry.needs.detail ? t("automations.fix.reconnectHint", { app: entry.needs.detail }) : t("automations.fix.reconnectHintAny")); return;
    case "approval": case "failing": case undefined: {
      const run = snapshot.runs.filter((item) => item.automationId === entry.id && item.conversationId).sort((a, b) => (b.startedAt ?? b.dueAt) - (a.startedAt ?? a.dueAt))[0];
      view.select(run?.chat ?? entry.chat);
      closePage();
    }
  }
}
const fixKey = { "sign-in": "automations.fix.signIn", credits: "automations.fix.credits", reconnect: "automations.fix.reconnect", approval: "automations.fix.approval", failing: "automations.fix.failing", "timed-out": "automations.runNow", "app-refused": "automations.fix.tryAgain" } as const;

/**
 * One automation: its name, then when it runs (the viewer's own time) and where. The switch alone
 * shows on or off; the second line names a problem or a run in progress.
 */
function AutomationRow({ entry, snapshot, view, selected, readOnly, hint }: { entry: Entry; snapshot: AutomationsSnapshot; view: CrewView; selected: boolean; readOnly: boolean; hint: (text: string) => void }) {
  const t = useT();
  const status = statusOf(entry);
  const where = [localTriggerPhrase(entry, snapshot.timeZone, snapshot.now), chatName(view.roster, entry.chat)];
  const line = status === "needs" ? statusLine(entry, snapshot.timeZone, snapshot.now)
    : [...where, ...(status === "running" || status === "queued" ? [statusWord(status)] : [])].join(" · ");
  return <div role="listitem" className={`group flex min-h-[52px] items-center gap-3 rounded-control px-3 py-2 ${selected ? "bg-selected" : "hover:bg-hover"}`}>
    <button type="button" className="min-w-0 flex-1 text-start" aria-label={status === "on" ? t("automations.list.rowOn", { name: entry.name }) : t("automations.list.rowStatus", { name: entry.name, status: statusLine(entry, snapshot.timeZone, snapshot.now) })} onClick={() => setPage({ panel: entry.id })}>
      <span className={`block truncate text-[13px] leading-[18px] ${selected ? "font-semibold" : "font-medium"}`}>{entry.name}</span>
      <span className={`flex min-w-0 items-center gap-1 text-xs ${status === "needs" ? "text-warning" : "text-muted"}`}>
        {status === "needs" && <TriangleAlert size={12} className="shrink-0" aria-hidden="true" />}<span className="truncate">{line}</span></span>
    </button>
    {entry.needs && <Button size="sm" className="shrink-0" onClick={() => fix(entry, snapshot, view, hint)}>{t(fixKey[entry.needs.reason])}</Button>}
    <Switch checked={entry.enabled} label={entry.name} disabled={readOnly}
      onChange={(on) => { forgetPausedByAll(entry.id); void act(() => api.setEnabled(entry.id, on)).catch((error) => view.report(problemText(error))); }} />
  </div>;
}

export function AutomationList({ entries, snapshot, view, grouped, panel, readOnly, filtered, hint }: {
  entries: Entry[]; snapshot: AutomationsSnapshot; view: CrewView; grouped: boolean; panel: string | null; readOnly: boolean; filtered: boolean; hint: (text: string) => void;
}) {
  const t = useT();
  // GP-19: the empty page offers one example, which opens New with it written in.
  if (!snapshot.automations.length) return <EmptyState layout="page" icon={<Zap size={20} />}
    action={<div className="flex flex-col items-center gap-2"><Button size="sm" variant="primary" onClick={() => setPage({ editing: { kind: "new" } })}>{t("automations.newAutomation")}</Button>
      <LinkButton onClick={() => setPage({ editing: { kind: "new", text: t("automations.list.tryExample") } })}>{t("automations.list.try", { example: t("automations.list.tryExample") })}</LinkButton></div>}>{t("automations.list.emptyTitle")}</EmptyState>;
  if (!entries.length) return <EmptyState>{t(filtered ? "automations.list.noMatch" : "automations.list.nothingYet")}</EmptyState>;
  const row = (entry: Entry) => <AutomationRow key={entry.id} entry={entry} snapshot={snapshot} view={view} selected={panel === entry.id} readOnly={readOnly} hint={hint} />;
  const active = entries.filter((entry) => entry.enabled || entry.needs);
  const paused = entries.filter((entry) => !entry.enabled && !entry.needs);
  if (grouped) return <div className="flex flex-col gap-5">{groupByChat(entries, view.roster).map((group) => <section key={`${group.chat.kind}:${group.chat.id}`} aria-label={group.name}>
    <h3 className="mb-1 px-3 text-xs font-semibold text-muted">{group.name}</h3>
    <div role="list" className="flex flex-col">{group.items.map(row)}</div>
  </section>)}</div>;
  return <div className="flex flex-col gap-5">
    {active.length > 0 && <div role="list" className="flex flex-col">{active.map(row)}</div>}
    {paused.length > 0 && <section aria-label={statusWord("paused")}>
      <h3 className="mb-1 px-3 text-xs font-semibold text-muted">{statusWord("paused")}</h3>
      <div role="list" className="flex flex-col">{paused.map(row)}</div>
    </section>}
  </div>;
}

export type StatusFilter = RunStatus | "all" | "problems";
const STATUS_FILTERS: readonly StatusFilter[] = ["all", "problems", "queued", "running", "done", "failed", "stopped", "limit", "missed", "skipped", "refused"];
const filterLabel = (value: StatusFilter) => value === "all" ? t("automations.list.allStatuses") : value === "problems" ? t("automations.list.problems") : runStatusWord(value);

/** Every run, newest first, with a status filter; optionally one automation's. */
/** The Runs view's status filter, shown in the page header beside the other filters. */
export function RunStatusFilter({ status, setStatus }: { status: StatusFilter; setStatus: (status: StatusFilter) => void }) {
  return <Select<StatusFilter> variant="chip" label={t("automations.list.status")} value={status} onChange={setStatus} options={STATUS_FILTERS.map((value) => ({ value, label: filterLabel(value) }))} />;
}

export function RunsView({ snapshot, view, runsOf, query, status, chat = null }: { snapshot: AutomationsSnapshot; view: CrewView; runsOf: string | null; query: string; status: StatusFilter; chat?: CrewChat | null }) {
  const t = useT();
  const [shown, setShown] = useState(50);
  const text = query.trim().toLowerCase();
  // Goal turns are listed under Goals above; one goal can take a hundred turns.
  // A bot's or channel's run log (its panel's Runs link): only the runs of its own automations.
  const ofChat = chat && !runsOf ? new Set(snapshot.automations.filter((entry) => sameChat(entry.chat, chat)).map((entry) => entry.id)) : null;
  const runs = snapshot.runs.filter((run) => (runsOf ? run.automationId === runsOf : run.cause !== "goal") && (!ofChat || ofChat.has(run.automationId))
    && (status === "all" || (status === "problems" ? ["failed", "limit", "refused", "missed"].includes(run.status) : run.status === status))
    && (!text || `${run.name} ${run.summary ?? ""} ${run.detail ?? ""}`.toLowerCase().includes(text)))
    .sort((a, b) => (b.startedAt ?? b.dueAt) - (a.startedAt ?? a.dueAt));
  const only = runsOf ? snapshot.automations.find((entry) => entry.id === runsOf)?.name ?? snapshot.runs.find((run) => run.automationId === runsOf)?.name : null;
  const goals = runsOf ? [] : snapshot.goals.filter((goal) => !text || goal.goal.toLowerCase().includes(text));
  return <div className="flex flex-col gap-2">
    {goals.length > 0 && <section aria-label={t("autoChat.goals")} className="mb-4">
      <h3 className="mb-1 px-1.5 text-xs font-semibold text-muted">{t("autoChat.goals")}</h3>
      <GoalList goals={goals} view={view} now={snapshot.now} timeZone={snapshot.timeZone} />
    </section>}
    {only && <p className="flex flex-wrap items-center gap-2 px-1.5 text-xs text-muted">{t("automations.list.runsOf", { name: only })} <LinkButton tone="accent" onClick={() => setPage({ runsOf: null })}>{t("automations.list.showAll")}</LinkButton></p>}
    {runs.length ? <div className="flex flex-col">{runs.slice(0, shown).map((run) => <div key={run.id} className="flex items-baseline gap-2">
      {!runsOf && <span className="w-40 shrink-0 truncate text-xs font-medium" title={run.name}>{run.name}</span>}
      <div className="min-w-0 flex-1"><RunLine run={run} view={view} timeZone={snapshot.timeZone} now={snapshot.now} /></div>
    </div>)}</div> : <p className="pt-10 text-center text-xs text-muted">{t("automations.list.noRuns")}</p>}
    {runs.length > shown && <LinkButton onClick={() => setShown(shown + 50)}>{t("automations.list.showMore")}</LinkButton>}
  </div>;
}
