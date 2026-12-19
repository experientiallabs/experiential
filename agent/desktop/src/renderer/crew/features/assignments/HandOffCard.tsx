import { useCallback, useEffect, useState, type FormEvent } from "react";
import type { Turn } from "../../../../shared.js";
import type { Assignment, AssignmentsApi } from "../../../../main/crew-features/assignments.js";
import { delegations } from "../../crew-events.js";
import { Button } from "../../../ui/index.js";
import type { CrewView } from "../../slots/types.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";
import { useT } from "../../locales/use-locale.js";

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

/** A conversation's hand-off records, read again whenever the assignments feature says they changed. */
export function useAssignmentRecords(conversationId: string | null): Assignment[] {
  const [records, setRecords] = useState<Assignment[]>([]);
  const reload = useCallback(() => {
    if (!conversationId) return;
    void api.list(conversationId).then(setRecords, () => {});
  }, [conversationId]);
  useEffect(reload, [reload]);
  useCrewFeatureEvent("assignments", "changed", (payload) => {
    if ((payload as { conversationId?: unknown })?.conversationId === conversationId) reload();
  });
  return records;
}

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

/** A teammate's question for the user, with its suggested answer and a reply box. */
export function Question({ item, view, busy }: { item: HandOffItem; view: CrewView; busy: boolean }) {
  const [text, setText] = useState("");
  const [sending, setSending] = useState(false);
  const t = useT();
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
  return <div className="assignment-question" role="group" aria-label={t("voice.assign.asks", { name: item.agent })}>
    <p className="text-[13px] text-ink">{item.question}</p>
    {canAnswer ? <form className="assignment-reply" onSubmit={submit}>
      {item.defaultAnswer && <Button size="sm" title={t("voice.assign.useSuggested")} disabled={sending} onClick={() => void send(item.defaultAnswer!)}>{item.defaultAnswer}</Button>}
      <input aria-label={t("voice.assign.answer", { name: item.agent })} placeholder={t("voice.assign.typeAnswer")} value={text} disabled={sending} onChange={(event) => setText(event.target.value)} />
      <Button size="sm" variant="primary" type="submit" disabled={sending || !text.trim()}>{t("voice.assign.send")}</Button>
    </form> : <p className="text-xs text-muted">{busy ? t("voice.assign.leadBusy") : item.status === "needs_input" ? t("voice.assign.leadDeciding") : null}</p>}
  </div>;
}

/** The message the app sends a lead for a person's answer: who asked, then the answer. The person sees only "You answered Orin: Europe". */
const ANSWER = /^Answer for (.+?) \(assignment [^)]+\), who asked "[\s\S]*?": ([\s\S]+)$/;
export function answeredPrompt(prompt: string): { name: string; answer: string } | null {
  const match = ANSWER.exec(prompt);
  return match ? { name: match[1]!, answer: match[2]!.trim() } : null;
}
