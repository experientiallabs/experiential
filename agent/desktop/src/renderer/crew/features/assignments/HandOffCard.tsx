import { useState, type FormEvent } from "react";
import { Check, CircleHelp, Clock, LoaderCircle, X } from "lucide-react";
import { crewAgentName, type CrewBot, type Turn } from "../../../../shared.js";
import type { Assignment, AssignmentsApi } from "../../../../main/crew-features/assignments.js";
import { Markdown } from "../../../components/Markdown.js";
import { BotAvatar } from "../../Avatar.js";
import { delegations } from "../../crew-events.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature } from "../../view.js";

const api = crewFeature<AssignmentsApi>("assignments");
type Status = Assignment["status"];

/** One task of a subagent call: from its assignment record, else (an older transcript) from the call's own output. */
export interface HandOffItem {
  key: string;
  agent: string;
  task: string;
  status: Status;
  outcome?: string;
  answer: string;
  problem?: string;
  question?: string;
  defaultAnswer?: string;
  record?: Assignment;
}

const LABELS: Record<Status, string> = {
  queued: "queued", working: "working", needs_input: "has a question", waiting: "waiting for you",
  done: "done", failed: "could not finish", cancelled: "stopped",
};

/** An answer without its closing `NEEDS INPUT:` lines, which the question block shows. */
const withoutQuestion = (text: string) => text.replace(/\n?NEEDS INPUT:[\s\S]*$/, "").trim();

/** Joins a call's tasks with their records. */
export function handOffItems(turn: Turn, toolId: string, records: readonly Assignment[], running: boolean): HandOffItem[] {
  const fromEvents = delegations(turn.events).filter((item) => item.callId === toolId);
  return fromEvents.map((item, index) => {
    const record = records.find((entry) => entry.callId === toolId && entry.index === index);
    const fallback: Status = item.status === "done" ? "done" : item.status === "failed" ? "failed" : running ? "working" : "cancelled";
    return {
      key: `${toolId}-${index}`, agent: item.agent, task: item.task, status: record?.status ?? fallback,
      ...(record?.outcome ? { outcome: record.outcome } : {}),
      answer: withoutQuestion(record?.status === "needs_input" || record?.status === "waiting" ? record.result ?? "" : item.answer),
      ...(record?.problem ?? item.problem ? { problem: record?.problem ?? item.problem } : {}),
      ...(record?.question ? { question: record.question } : {}),
      ...(record?.defaultAnswer ? { defaultAnswer: record.defaultAnswer } : {}),
      ...(record ? { record } : {}),
    };
  });
}

function StatusMark({ status }: { status: Status }) {
  if (status === "working") return <LoaderCircle size={12} className="animate-spin" />;
  if (status === "done") return <Check size={12} />;
  if (status === "queued") return <Clock size={12} />;
  if (status === "needs_input" || status === "waiting") return <CircleHelp size={12} />;
  return <X size={12} />;
}

function Question({ item, view, busy }: { item: HandOffItem; view: CrewView; busy: boolean }) {
  const [text, setText] = useState("");
  const [sending, setSending] = useState(false);
  const record = item.record!;
  const canAnswer = item.status === "waiting" && !busy;
  const send = async (answer: string) => {
    if (!answer.trim() || !view.conversationId) return;
    setSending(true);
    try { await api.answer(view.conversationId, record.id, answer); setText(""); }
    catch (error) { view.report(error instanceof Error ? error.message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "") : String(error)); }
    finally { setSending(false); }
  };
  const submit = (event: FormEvent) => { event.preventDefault(); void send(text); };
  return <div className="assignment-question" role="group" aria-label={`${item.agent} asks`}>
    <p className="text-[13px]">{item.question}</p>
    {canAnswer ? <form className="assignment-reply" onSubmit={submit}>
      {item.defaultAnswer && <button type="button" className="button" title="Use the suggested answer" disabled={sending} onClick={() => void send(item.defaultAnswer!)}>{item.defaultAnswer}</button>}
      <input aria-label={`Answer ${item.agent}`} placeholder="Type an answer" value={text} disabled={sending} onChange={(event) => setText(event.target.value)} />
      <button type="submit" className="button" disabled={sending || !text.trim()}>Send</button>
    </form> : <p className="text-xs text-muted">{busy ? "Answer when the lead is done." : item.status === "needs_input" ? "The lead is deciding or asking you." : null}</p>}
  </div>;
}

/** A hand-off card per task of a subagent call: who, what, where it stands, and its answer or question. */
export function HandOffCards({ items, bots, running, view }: { items: HandOffItem[]; bots: readonly CrewBot[]; running: boolean; view: CrewView }) {
  const byAgent = new Map(bots.map((bot) => [crewAgentName(bot), bot]));
  const busy = view.conversationId ? view.state.active.some((run) => run.conversationId === view.conversationId) : running;
  return <>{items.map((item) => {
    const teammate = byAgent.get(item.agent.toLowerCase());
    const name = teammate?.name ?? item.agent;
    const label = item.status === "cancelled" && item.outcome && item.outcome !== "stopped" ? item.outcome : LABELS[item.status];
    const failed = item.status === "failed";
    return <section key={item.key} className="crew-handoff" data-status={item.status} aria-label={`Handed to ${name}`}>
      <div className="flex items-center gap-2 text-[13px]">
        {teammate ? <BotAvatar bot={teammate} size={22} state={item.status === "working" ? "working" : undefined} /> : null}
        <strong>{name}</strong>
        {teammate?.role && <span className="text-xs text-muted">{teammate.role}</span>}
        <span className={`ml-auto flex items-center gap-1 text-xs ${failed ? "text-danger" : "text-muted"}`} title={item.record ? `Assignment ${item.record.id}` : undefined}>
          <StatusMark status={item.status} />{label}
        </span>
      </div>
      <p className="crew-handoff-task" title={item.task}>{item.task}</p>
      {item.answer && <div className="text-sm"><Markdown content={item.answer} /></div>}
      {item.question && item.record && <Question item={item} view={view} busy={busy} />}
      {item.problem && <p role="alert" className="text-xs text-danger">{item.problem}</p>}
    </section>;
  })}</>;
}
