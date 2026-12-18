/** The List view: one sentence per automation with its status, a Fix action when it needs the user, and a switch. */
import { useState } from "react";
import { Zap } from "lucide-react";
import type { AutomationsSnapshot, RunStatus } from "../../../main/crew/automations/types.js";
import type { CrewView } from "../slots/types.js";
import { RunLine } from "./AutomationPanel.js";
import { GoalList } from "./Goals.js";
import { groupByChat, problemText, runStatusWord, sentence, statusLine, statusOf, type Entry } from "./logic.js";
import { act, api, closePage, forgetPausedByAll, setPage } from "./store.js";
import { LinkButton, StatusDot, Switch } from "./ui.js";

/** What the Fix button does for each reason; a reason the page cannot fix itself gets a hint line. */
function fix(entry: Entry, snapshot: AutomationsSnapshot, view: CrewView, hint: (text: string) => void) {
  switch (entry.needs?.reason) {
    case "sign-in": hint("Sign in again from the account menu at the bottom of the sidebar."); return;
    case "credits": void window.desktop.openCredits().catch(() => hint("Could not open the Credits page in your browser.")); return;
    case "reconnect": hint(`Reconnect ${entry.needs.detail || "the app"} in Settings, under Connectors.`); return;
    case "approval": case "failing": case undefined: {
      const run = snapshot.runs.filter((item) => item.automationId === entry.id && item.conversationId).sort((a, b) => (b.startedAt ?? b.dueAt) - (a.startedAt ?? a.dueAt))[0];
      view.select(run?.chat ?? entry.chat);
      closePage();
    }
  }
}
const fixLabel = { "sign-in": "Sign in", credits: "Add credits", reconnect: "Reconnect", approval: "Answer", failing: "See the run" } as const;

function AutomationRow({ entry, snapshot, view, selected, readOnly, hint }: { entry: Entry; snapshot: AutomationsSnapshot; view: CrewView; selected: boolean; readOnly: boolean; hint: (text: string) => void }) {
  const status = statusOf(entry);
  return <div role="listitem" className={`group flex items-start gap-3 rounded-md px-3 py-2.5 ${selected ? "bg-accent-soft" : "hover:bg-hover"}`}>
    <StatusDot status={status} />
    <button type="button" className="min-w-0 flex-1 text-left" aria-label={`${entry.name}, ${status === "on" ? "on" : statusLine(entry, snapshot.timeZone, snapshot.now)}`} onClick={() => setPage({ panel: entry.id })}>
      <span className="block text-[13px] font-medium leading-snug">{sentence(entry, view.roster, snapshot.timeZone)}</span>
      <span className={`mt-0.5 block text-xs ${status === "needs" ? "text-danger" : "text-muted"}`}>{statusLine(entry, snapshot.timeZone, snapshot.now)}</span>
    </button>
    {entry.needs && <button type="button" className="button shrink-0 px-2! py-1! text-xs" onClick={() => fix(entry, snapshot, view, hint)}>{fixLabel[entry.needs.reason]}</button>}
    <Switch checked={entry.enabled} label={entry.name} disabled={readOnly}
      onChange={(on) => { forgetPausedByAll(entry.id); void act(() => api.setEnabled(entry.id, on)).catch((error) => view.report(problemText(error))); }} />
  </div>;
}

export function AutomationList({ entries, snapshot, view, grouped, panel, readOnly, filtered, hint }: {
  entries: Entry[]; snapshot: AutomationsSnapshot; view: CrewView; grouped: boolean; panel: string | null; readOnly: boolean; filtered: boolean; hint: (text: string) => void;
}) {
  if (!snapshot.automations.length) return <div className="mx-auto flex max-w-[420px] flex-col items-center gap-3 pt-[14vh] text-center">
    <Zap size={22} className="text-muted" aria-hidden="true" />
    <p className="text-[15px] font-medium">Your bots can do things on their own.</p>
    <button type="button" className="text-xs text-accent" onClick={() => setPage({ editing: { kind: "new", text: "Every morning, summarize my inbox" } })}>Try: every morning, summarize my inbox</button>
  </div>;
  if (!entries.length) return <p className="pt-10 text-center text-xs text-muted">{filtered ? "No automation matches." : "Nothing here yet."}</p>;
  const row = (entry: Entry) => <AutomationRow key={entry.id} entry={entry} snapshot={snapshot} view={view} selected={panel === entry.id} readOnly={readOnly} hint={hint} />;
  const active = entries.filter((entry) => entry.enabled || entry.needs);
  const paused = entries.filter((entry) => !entry.enabled && !entry.needs);
  if (grouped) return <div className="flex flex-col gap-5">{groupByChat(entries, view.roster).map((group) => <section key={`${group.chat.kind}:${group.chat.id}`} aria-label={group.name}>
    <h3 className="mb-1 px-3 text-xs font-semibold text-muted">{group.name}</h3>
    <div role="list" className="flex flex-col">{group.items.map(row)}</div>
  </section>)}</div>;
  return <div className="flex flex-col gap-5">
    {active.length > 0 && <div role="list" className="flex flex-col">{active.map(row)}</div>}
    {paused.length > 0 && <section aria-label="Paused">
      <h3 className="mb-1 px-3 text-xs font-semibold text-muted">Paused <span className="font-normal">· history is kept; nothing new runs</span></h3>
      <div role="list" className="flex flex-col">{paused.map(row)}</div>
    </section>}
  </div>;
}

const STATUS_FILTERS: { value: RunStatus | "all" | "problems"; label: string }[] = [
  { value: "all", label: "All statuses" }, { value: "problems", label: "Problems" },
  ...(["queued", "running", "done", "failed", "stopped", "limit", "missed", "skipped", "refused"] as const).map((value) => ({ value, label: runStatusWord[value] })),
];

/** Every run, newest first, with a status filter; optionally one automation's. */
export function RunsView({ snapshot, view, runsOf, query }: { snapshot: AutomationsSnapshot; view: CrewView; runsOf: string | null; query: string }) {
  const [status, setStatus] = useState<(typeof STATUS_FILTERS)[number]["value"]>("all");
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
    {goals.length > 0 && <section aria-label="Goals" className="mb-4">
      <h3 className="mb-1 px-1.5 text-xs font-semibold text-muted">Goals</h3>
      <GoalList goals={goals} view={view} now={snapshot.now} timeZone={snapshot.timeZone} />
    </section>}
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <select aria-label="Status" value={status} onChange={(event) => setStatus(event.target.value as typeof status)} className="h-8 rounded-md border border-line-strong bg-surface px-2 text-xs">
        {STATUS_FILTERS.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}</select>
      {only && <span className="text-muted">Runs of "{only}" <LinkButton tone="accent" onClick={() => setPage({ runsOf: null })}>Show all</LinkButton></span>}
    </div>
    {runs.length ? <div className="flex flex-col">{runs.slice(0, shown).map((run) => <div key={run.id} className="flex items-baseline gap-2">
      {!runsOf && <span className="w-40 shrink-0 truncate text-xs font-medium" title={run.name}>{run.name}</span>}
      <div className="min-w-0 flex-1"><RunLine run={run} view={view} timeZone={snapshot.timeZone} now={snapshot.now} /></div>
    </div>)}</div> : <p className="pt-10 text-center text-xs text-muted">No runs match.</p>}
    {runs.length > shown && <LinkButton onClick={() => setShown(shown + 50)}>Show more runs</LinkButton>}
  </div>;
}
