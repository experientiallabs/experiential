import { ChevronDown, ChevronRight } from "lucide-react";
import { useState } from "react";
import { crewAgentName, type CrewBot } from "../../../../shared.js";
import { Markdown } from "../../../components/Markdown.js";
import { Button, Card, type Status, StatusDot } from "../../../ui/index.js";
import { BotAvatar } from "../../Avatar.js";
import { delegations, type Delegation } from "../../crew-events.js";
import type { CrewView } from "../../slots/types.js";
import { chipText, doneWhen, filesIn, handoffState, leadAnswers, recordState, shownAnswer, type HandoffState } from "./handoff-model.js";
import { handOffItems, Question, useAssignmentRecords, type HandOffItem } from "../assignments/HandOffCard.js";
import { handoffQuestions } from "../../chat/activity/handoffs.js";
import { TeammateQuestion } from "../../chat/cards/index.js";
import { useT } from "../../locales/use-locale.js";
import { Exchange, toolsUsed } from "./exchange.js";

const byAgent = (bots: readonly CrewBot[], agent: string) => bots.find((bot) => crewAgentName(bot) === agent.toLowerCase());
/** The one status of a hand-off, as the shared status dot: waiting for you is warning, a failure is danger. */
const dotOf = (state: HandoffState): Status => state === "working" ? "working" : state === "done" ? "on"
  : state === "waiting" || state === "asking" || state === "answer" ? "waiting" : state === "failed" ? "error" : "off";

/** A failure's reason, logged and kept behind Details: the card says it in words, never as a raw error. */
function Problem({ text }: { text: string }) {
  const t = useT();
  return <details className="crew-handoff-details"><summary><ChevronRight size={12} aria-hidden="true" />{t("ui.details")}</summary><p>{text.replace(/^\d{3} \([^)]*\):\s*/, "")}</p></details>;
}

/**
 * One task a lead handed a teammate: who, its status, the task, and the teammate's reply. The
 * assignments feature's record (when there is one) gives the exact state, the outcome and the
 * teammate's question with its answer box.
 */
function HandoffCard({ item, record, view, running, conversationId, lead, asked, picked, tools }: { item: Delegation; record?: HandOffItem; view: CrewView; running: boolean; conversationId: string; lead?: CrewBot;
  /** The tools the teammate used, for the exchange view. */
  tools: string[];
  /** The teammate's question to its lead (ask_lead), and the answer the lead picked itself by handing the task back with one. */
  asked?: { question: string; options: string[] }; picked?: string;
}) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const teammate = byAgent(view.roster.bots, item.agent);
  const name = teammate?.name ?? item.agent;
  const pending = view.reviews.some((review) => review.conversationId === conversationId);
  const state = record?.record ? recordState(record.status, pending) : handoffState(item, running, pending);
  // A hand-back the app refused (a lead below Full access may not answer for the person) picked nothing: the question still waits.
  const chosen = record?.record && (record.status === "waiting" || record.status === "needs_input") ? undefined : picked;
  const criteria = doneWhen(item.task);
  const reply = record?.record ? record.answer : item.answer;
  const files = filesIn(reply);
  const answer = shownAnswer(reply);
  const problem = record?.problem ?? item.problem;
  // A stop with a reason (the team was cancelled, a limit) says it instead of "Stopped".
  const status = state === "stopped" && record?.outcome && record.outcome !== "stopped" ? record.outcome : chipText(state);
  const busy = view.state.active.some((run) => run.conversationId === conversationId);
  return <Card className="crew-handoff" data-status={item.status} data-state={state} aria-label={t("crew.thread.handedTo", { name })}>
    <div className="crew-handoff-head">
      {teammate ? <BotAvatar bot={teammate} size={24} /> : null}
      <strong>{name}</strong>
      {teammate?.role && <span className="min-w-0 truncate text-xs text-muted">{teammate.role}</span>}
      <StatusDot status={dotOf(state)} className="ms-auto">{status}</StatusDot>
    </div>
    <p className="crew-handoff-task" data-open={open ? "" : undefined} title={item.task}>{item.task.replace(/^\s*done when:.*$/im, "").trim()}</p>
    {criteria && <p className="crew-handoff-meta">{t("teams.handoff.doneWhen", { criteria })}</p>}
    {answer && !open && <div className="crew-handoff-answer crew-handoff-clip"><Markdown content={answer} /></div>}
    {/* "Open the exchange": the teammate's own lines (its task, tools, question and reply), or why there is nothing yet. */}
    {open && <Exchange lead={record?.record?.requester.name ?? lead?.name ?? view.bot?.name ?? ""} name={name} task={item.task} state={state} {...record ? { record } : {}} tools={tools} answer={answer} {...problem ? { problem } : {}} />}
    {files.length > 0 && <p className="crew-handoff-meta">{t("teams.handoff.files", { files: files.join(", ") })}</p>}
    {/* A question the lead answers ("Picked by Nova: ...", or waiting for its pick); a question for you has the answer box. */}
    {asked || (chosen && record?.question)
      ? <TeammateQuestion question={{ question: asked?.question ?? record!.question!, options: asked?.options ?? [], ...chosen ? { answer: chosen } : {} }}
        teammate={name} handle={item.agent} lead={record?.record?.requester.name ?? lead?.name ?? view.bot?.name ?? ""} running={running} />
      : record?.question && record.record && <Question item={record} view={view} busy={busy} />}
    {state === "failed" && problem && <Problem text={problem} />}
    {state === "stopped" && <p className="crew-handoff-meta">{t("teams.handoff.stoppedHere", { name })}</p>}
    <Button size="sm" variant="ghost" className="-ms-2 self-start" aria-expanded={open} onClick={() => setOpen(!open)}>
      {open ? (lead ? t("teams.handoff.backTo", { name: lead.name }) : t("teams.handoff.backToLead")) : t("teams.handoff.openExchange", { name })}<ChevronDown size={14} aria-hidden="true" className={open ? "rotate-180" : ""} />
    </Button>
  </Card>;
}

/** The subagent tool, drawn as one card per task it handed out. */
export function SubagentCards({ toolId, turn, running, view }: { toolId: string; turn: Parameters<typeof handOffItems>[0]; running: boolean; view: CrewView }) {
  const items = delegations(turn.events).filter((item) => item.callId === toolId);
  const records = handOffItems(turn, toolId, useAssignmentRecords(view.conversationId), running);
  const conversationId = view.conversationId ?? "";
  const lead = view.roster.bots.find((bot) => bot.id === view.channel?.leadId);
  // A later call in the same turn that hands a task back with `answer` is the lead picking the answer itself.
  const asked = handoffQuestions(turn.events).get(toolId) ?? [];
  const picked = leadAnswers(turn.events, toolId);
  return <>{items.map((item, index) => <HandoffCard key={`${toolId}-${index}`} item={item} record={records[index]} view={view} running={running} conversationId={conversationId} lead={lead}
    {...asked[index] ? { asked: asked[index] } : {}} {...picked[index] ? { picked: picked[index] } : {}} tools={toolsUsed(turn.events, toolId, index)} />)}</>;
}

/** A hand_off tool call (a bot handing work to a bot in another department), or its refusal. */
export function HandoffResult({ args, output, done, error, view }: { args: Record<string, unknown>; output: string; done: boolean; error: boolean; view: CrewView }) {
  const t = useT();
  const target = typeof args.bot === "string" ? view.roster.bots.find((bot) => bot.id === args.bot || bot.name.toLowerCase() === String(args.bot).toLowerCase()) : undefined;
  const refused = error || /^couldn't reach/i.test(output.trim());
  const name = target?.name ?? (typeof args.bot === "string" ? args.bot : t("teams.problems.aBot"));
  const reason = refused ? output.replace(/^couldn't reach[^.:]*[.:]\s*/i, "").trim() : "";
  return <Card className="crew-handoff" data-state={refused ? "failed" : done ? "done" : "working"} aria-label={refused ? t("teams.handoff.couldNotReach", { name }) : t("crew.thread.handedTo", { name })}>
    <div className="crew-handoff-head">
      {target && <BotAvatar bot={target} size={24} />}
      <strong>{refused ? t("teams.handoff.couldNotReach", { name }) : t("crew.thread.handedTo", { name })}</strong>
      <StatusDot status={refused ? "error" : done ? "on" : "working"} className="ms-auto">{refused ? t("teams.handoff.refused") : done ? t("teams.handoff.sent") : t("teams.handoff.sending")}</StatusDot>
    </div>
    {!refused && output && <p className="crew-handoff-task">{output}</p>}
    {refused && reason && <Problem text={reason} />}
  </Card>;
}
