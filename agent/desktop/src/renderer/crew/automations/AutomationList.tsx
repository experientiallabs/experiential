/** The List view: one sentence per automation with its status, a Fix action when it needs the user, and a switch. */
import { useState } from "react";
import { Zap } from "lucide-react";
import type { AutomationsSnapshot, RunStatus } from "../../../main/crew/automations/types.js";
import type { CrewView } from "../slots/types.js";
import { t, useT } from "../locales/use-locale.js";
import { RunLine } from "./AutomationPanel.js";
import { GoalList } from "./Goals.js";
import { groupByChat, problemText, runStatusWord, sentence, statusLine, statusOf, statusWord, type Entry } from "./logic.js";
import { act, api, closePage, forgetPausedByAll, setPage } from "./store.js";
import { LinkButton, StatusDot, Switch } from "./ui.js";

/** What the Fix button does for each reason; a reason the page cannot fix itself gets a hint line. */
function fix(entry: Entry, snapshot: AutomationsSnapshot, view: CrewView, hint: (text: string) => void) {
  switch (entry.needs?.reason) {
    case "sign-in": hint(t("automations.fix.signInHint")); return;
    case "credits": void window.desktop.openCredits().catch(() => hint(t("automations.fix.creditsFailed"))); return;
    case "reconnect": hint(entry.needs.detail ? t("automations.fix.reconnectHint", { app: entry.needs.detail }) : t("automations.fix.reconnectHintAny")); return;
    case "approval": case "failing": case undefined: {
      const run = snapshot.runs.filter((item) => item.automationId === entry.id && item.conversationId).sort((a, b) => (b.startedAt ?? b.dueAt) - (a.startedAt ?? a.dueAt))[0];
      view.select(run?.chat ?? entry.chat);
      closePage();
    }
  }
}
const fixKey = { "sign-in": "automations.fix.signIn", credits: "automations.fix.credits", reconnect: "automations.fix.reconnect", approval: "automations.fix.approval", failing: "automations.fix.failing" } as const;

function AutomationRow({ entry, snapshot, view, selected, readOnly, hint }: { entry: Entry; snapshot: AutomationsSnapshot; view: CrewView; selected: boolean; readOnly: boolean; hint: (text: string) => void }) {
  const t = useT();
  const status = statusOf(entry);
  return <div role="listitem" className={`group flex items-start gap-3 rounded-md px-3 py-2.5 ${selected ? "bg-accent-soft" : "hover:bg-hover"}`}>
    <StatusDot status={status} />
    <button type="button" className="min-w-0 flex-1 text-start" aria-label={status === "on" ? t("automations.list.rowOn", { name: entry.name }) : t("automations.list.rowStatus", { name: entry.name, status: statusLine(entry, snapshot.timeZone, snapshot.now) })} onClick={() => setPage({ panel: entry.id })}>
      <span className="block text-[13px] font-medium leading-snug">{sentence(entry, view.roster, snapshot.timeZone)}</span>
      <span className={`mt-0.5 block text-xs ${status === "needs" ? "text-danger" : "text-muted"}`}>{statusLine(entry, snapshot.timeZone, snapshot.now)}</span>
    </button>
    {entry.needs && <button type="button" className="button shrink-0 px-2! py-1! text-xs" onClick={() => fix(entry, snapshot, view, hint)}>{t(fixKey[entry.needs.reason])}</button>}
    <Switch checked={entry.enabled} label={entry.name} disabled={readOnly}
      onChange={(on) => { forgetPausedByAll(entry.id); void act(() => api.setEnabled(entry.id, on)).catch((error) => view.report(problemText(error))); }} />
  </div>;
}

export function AutomationList({ entries, snapshot, view, grouped, panel, readOnly, filtered, hint }: {
  entries: Entry[]; snapshot: AutomationsSnapshot; view: CrewView; grouped: boolean; panel: string | null; readOnly: boolean; filtered: boolean; hint: (text: string) => void;
}) {
  const t = useT();
  if (!snapshot.automations.length) return <div className="mx-auto flex max-w-[420px] flex-col items-center gap-3 pt-[14vh] text-center">
    <Zap size={22} className="text-muted" aria-hidden="true" />
    <p className="text-[15px] font-medium">{t("automations.list.emptyTitle")}</p>
    <button type="button" className="text-xs text-accent" onClick={() => setPage({ editing: { kind: "new", text: t("automations.list.emptyText") } })}>{t("automations.list.emptyTry")}</button>
  </div>;
  if (!entries.length) return <p className="pt-10 text-center text-xs text-muted">{t(filtered ? "automations.list.noMatch" : "automations.list.nothingYet")}</p>;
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
      <h3 className="mb-1 px-3 text-xs font-semibold text-muted">{statusWord("paused")} <span className="font-normal">· {t("automations.list.pausedNote")}</span></h3>
      <div role="list" className="flex flex-col">{paused.map(row)}</div>
    </section>}
  </div>;
}

type StatusFilter = RunStatus | "all" | "problems";
const STATUS_FILTERS: readonly StatusFilter[] = ["all", "problems", "queued", "running", "done", "failed", "stopped", "limit", "missed", "skipped", "refused"];
const filterLabel = (value: StatusFilter) => value === "all" ? t("automations.list.allStatuses") : value === "problems" ? t("automations.list.problems") : runStatusWord(value);

/** Every run, newest first, with a status filter; optionally one automation's. */
export function RunsView({ snapshot, view, runsOf, query }: { snapshot: AutomationsSnapshot; view: CrewView; runsOf: string | null; query: string }) {
  const t = useT();
  const [status, setStatus] = useState<StatusFilter>("all");
  const [shown, setShown] = useState(50);
  const text = query.trim().toLowerCase();
  // Goal turns are listed under Goals above; one goal can take a hundred turns.
  const runs = snapshot.runs.filter((run) => (runsOf ? run.automationId === runsOf : run.cause !== "goal")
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
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <select aria-label={t("automations.list.status")} value={status} onChange={(event) => setStatus(event.target.value as typeof status)} className="h-8 rounded-md border border-line-strong bg-surface px-2 text-xs">
        {STATUS_FILTERS.map((value) => <option key={value} value={value}>{filterLabel(value)}</option>)}</select>
      {only && <span className="text-muted">{t("automations.list.runsOf", { name: only })} <LinkButton tone="accent" onClick={() => setPage({ runsOf: null })}>{t("automations.list.showAll")}</LinkButton></span>}
    </div>
    {runs.length ? <div className="flex flex-col">{runs.slice(0, shown).map((run) => <div key={run.id} className="flex items-baseline gap-2">
      {!runsOf && <span className="w-40 shrink-0 truncate text-xs font-medium" title={run.name}>{run.name}</span>}
      <div className="min-w-0 flex-1"><RunLine run={run} view={view} timeZone={snapshot.timeZone} now={snapshot.now} /></div>
    </div>)}</div> : <p className="pt-10 text-center text-xs text-muted">{t("automations.list.noRuns")}</p>}
    {runs.length > shown && <LinkButton onClick={() => setShown(shown + 50)}>{t("automations.list.showMore")}</LinkButton>}
  </div>;
}
