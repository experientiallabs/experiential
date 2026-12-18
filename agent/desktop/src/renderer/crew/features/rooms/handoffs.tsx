import { Check, ChevronDown, CircleHelp, Clock, LoaderCircle, Square, X } from "lucide-react";
import { useState } from "react";
import { crewAgentName, type CrewBot } from "../../../../shared.js";
import { Markdown } from "../../../components/Markdown.js";
import { BotAvatar } from "../../Avatar.js";
import { delegations, type Delegation } from "../../crew-events.js";
import type { ComposerAddonProps, CrewView } from "../../slots/types.js";
import { chipText, doneWhen, exchangeLine, filesIn, handoffState, recordState, type HandoffState } from "./handoff-model.js";
import { handOffItems, Question, useAssignmentRecords, type HandOffItem } from "../assignments/HandOffCard.js";
import { useT } from "../../locales/use-locale.js";

const byAgent = (bots: readonly CrewBot[], agent: string) => bots.find((bot) => crewAgentName(bot) === agent.toLowerCase());
const icon = (state: HandoffState) => state === "working" ? <LoaderCircle size={12} className="animate-spin" />
  : state === "done" ? <Check size={12} /> : state === "waiting" ? <span className="crew-chip-dot" aria-hidden="true" />
  : state === "queued" ? <Clock size={12} /> : state === "asking" || state === "answer" ? <CircleHelp size={12} /> : <X size={12} />;

/**
 * One task a lead handed a teammate: who, the status chip, the task, and the teammate's reply. The
 * assignments feature's record (when there is one) gives the exact state, the outcome and the
 * teammate's question with its answer box.
 */
function HandoffCard({ item, record, view, running, conversationId, lead }: { item: Delegation; record?: HandOffItem; view: CrewView; running: boolean; conversationId: string; lead?: CrewBot }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const teammate = byAgent(view.roster.bots, item.agent);
  const name = teammate?.name ?? item.agent;
  const pending = view.reviews.some((review) => review.conversationId === conversationId);
  const state = record?.record ? recordState(record.status, pending) : handoffState(item, running, pending);
  const criteria = doneWhen(item.task);
  const reply = record?.record ? record.answer : item.answer;
  const files = filesIn(reply);
  const answer = reply.trim() === "(no answer)" ? "" : reply;
  const problem = record?.problem ?? item.problem;
  // A stop with a reason (the team was cancelled, a limit) says it instead of "stopped".
  const chip = state === "stopped" && record?.outcome && record.outcome !== "stopped" ? record.outcome : chipText(state, problem);
  const busy = view.state.active.some((run) => run.conversationId === conversationId);
  return <section className="crew-handoff" data-status={item.status} data-state={state} aria-label={t("crew.thread.handedTo", { name })}>
    <div className="flex items-center gap-2 text-[13px]">
      {teammate ? <BotAvatar bot={teammate} size={22} state={state === "working" ? "working" : undefined} /> : null}
      <strong>{name}</strong>
      {teammate?.role && <span className="text-xs text-muted">{teammate.role}</span>}
      <span className="crew-chip ml-auto" data-state={state} title={record?.record ? t("teams.handoff.assignment", { id: record.record.id }) : undefined}>{icon(state)}{chip}</span>
    </div>
    <p className="crew-handoff-task" data-open={open ? "" : undefined} title={item.task}>{item.task.replace(/^\s*done when:.*$/im, "").trim()}</p>
    {criteria && <p className="text-[11px] text-muted">{t("teams.handoff.doneWhen", { criteria })}</p>}
    {answer && <div className={`text-sm ${open ? "" : "crew-handoff-clip"}`}><Markdown content={answer} /></div>}
    {files.length > 0 && <p className="text-[11px] text-muted">{t("teams.handoff.files", { files: files.join(", ") })}</p>}
    {record?.question && record.record && <Question item={record} view={view} busy={busy} />}
    {state === "stopped" && <p className="text-[11px] text-muted">{t("teams.handoff.stoppedHere", { name })}</p>}
    {(item.answer.length > 400 || item.task.length > 200) && <button type="button" className="crew-room-link -ml-2 mt-1 inline-flex items-center gap-1" aria-expanded={open} onClick={() => setOpen(!open)}>
      {open ? (lead ? t("teams.handoff.backTo", { name: lead.name }) : t("teams.handoff.backToLead")) : t("teams.handoff.openExchange", { name })}<ChevronDown size={12} className={open ? "rotate-180" : ""} />
    </button>}
  </section>;
}

/** The subagent tool, drawn as one card per task it handed out. */
export function SubagentCards({ toolId, turn, running, view }: { toolId: string; turn: Parameters<typeof handOffItems>[0]; running: boolean; view: CrewView }) {
  const items = delegations(turn.events).filter((item) => item.callId === toolId);
  const records = handOffItems(turn, toolId, useAssignmentRecords(view.conversationId), running);
  const conversationId = view.conversationId ?? "";
  const lead = view.roster.bots.find((bot) => bot.id === view.channel?.leadId);
  return <>{items.map((item, index) => <HandoffCard key={`${toolId}-${index}`} item={item} record={records[index]} view={view} running={running} conversationId={conversationId} lead={lead} />)}</>;
}

/** A hand_off tool call (a bot handing work to a bot in another department), or its refusal. */
export function HandoffResult({ args, output, done, error, view }: { args: Record<string, unknown>; output: string; done: boolean; error: boolean; view: CrewView }) {
  const t = useT();
  const target = typeof args.bot === "string" ? view.roster.bots.find((bot) => bot.id === args.bot || bot.name.toLowerCase() === String(args.bot).toLowerCase()) : undefined;
  const refused = error || /^couldn't reach/i.test(output.trim());
  const name = target?.name ?? (typeof args.bot === "string" ? args.bot : t("teams.problems.aBot"));
  return <section className="crew-handoff" data-state={refused ? "failed" : done ? "done" : "working"} aria-label={refused ? t("teams.handoff.couldNotReach", { name }) : t("crew.thread.handedTo", { name })}>
    <div className="flex items-center gap-2 text-[13px]">
      {target && <BotAvatar bot={target} size={22} />}
      <strong>{refused ? t("teams.handoff.couldNotReach", { name }) : t("crew.thread.handedTo", { name })}</strong>
      <span className="crew-chip ml-auto" data-state={refused ? "failed" : done ? "done" : "working"}>{refused ? <X size={12} /> : done ? <Check size={12} /> : <LoaderCircle size={12} className="animate-spin" />}{refused ? t("teams.handoff.refused") : done ? t("teams.handoff.sent") : t("teams.handoff.sending")}</span>
    </div>
    {output && <p className="crew-handoff-task">{refused ? output.replace(/^couldn't reach[^.:]*[.:]\s*/i, "") || output : output}</p>}
  </section>;
}

/** Above the message box while the open chat's lead waits on a teammate: who is doing what, with Stop. */
export function ExchangeLine({ view }: ComposerAddonProps) {
  const t = useT();
  const id = view.conversationId;
  const run = view.state.active.find((entry) => entry.conversationId === id);
  const turn = run ? view.turns.find((entry) => entry.id === run.runId) : undefined;
  if (!id || !turn) return null;
  const items = delegations(turn.events);
  const item = items.find((entry) => entry.status === "working") ?? items.at(-1);
  if (!item) return null;
  const lead = view.roster.bots.find((bot) => bot.id === (view.bot?.id ?? view.channel?.leadId))?.name ?? t("crew.app.theLead");
  const teammate = byAgent(view.roster.bots, item.agent)?.name ?? item.agent;
  return <div className="crew-exchange-line" role="status">
    {item.status === "working" ? <LoaderCircle size={12} className="animate-spin" /> : item.status === "done" ? <Check size={12} /> : <X size={12} />}
    <span className="min-w-0 flex-1 truncate">{exchangeLine(lead, teammate, item, turn.events)}</span>
    {item.status === "working" && <button type="button" className="crew-room-link inline-flex items-center gap-1" onClick={() => void window.desktop.stop(id).catch((error: Error) => view.report(error.message))}>
      <Square size={10} className="fill-current" />{t("autoChat.stop")}</button>}
  </div>;
}
