import type { ApprovalRecord, RunEvent, Turn } from "../shared.js";

/** Replay and live delivery share sequence IDs, so an in-flight history read cannot duplicate text. */
export function mergeTurns(current: Turn[], incoming: Turn[]): Turn[] {
  const result = new Map(current.map((turn) => [turn.id, turn]));
  for (const turn of incoming) {
    const events = new Map((result.get(turn.id)?.events ?? []).map((event) => [event.seq, event]));
    for (const event of turn.events) events.set(event.seq, event);
    result.set(turn.id, { ...result.get(turn.id), ...turn, events: [...events.values()].sort((a, b) => a.seq - b.seq) });
  }
  return [...result.values()].sort((a, b) => a.index - b.index);
}
/** Adds an answered approval to its turn, once (history and the live event can both carry it). */
export function withApproval(turns: Turn[], runId: string, record: ApprovalRecord): Turn[] {
  return turns.map((turn) => turn.id !== runId || turn.approvals?.some((entry) => entry.id === record.id) ? turn
    : { ...turn, approvals: [...turn.approvals ?? [], record] });
}
/** One tool call of a turn, as it stands. */
export interface ToolView { name: string; args: Record<string, unknown>; output: string; done: boolean; error: boolean }
export function turnView(events: RunEvent[]) {
  const start = events.find((event) => event.type === "run_start");
  const end = events.findLast((event) => event.type === "run_end");
  const tools = new Map<string, ToolView>();
  for (const event of events) {
    if (event.type === "tool_start") tools.set(event.id, { name: event.name, args: event.args, output: "", done: false, error: false });
    if (event.type === "tool_update") { const tool = tools.get(event.id); if (tool) tool.output = event.output; }
    if (event.type === "tool_end") { const tool = tools.get(event.id); if (tool) Object.assign(tool, { output: event.output, done: true, error: event.isError }); }
  }
  return {
    prompt: start?.prompt ?? "", model: start?.model ?? "", status: end?.status,
    text: events.flatMap((event) => event.type === "text" ? [event.delta] : []).join(""),
    thinking: events.flatMap((event) => event.type === "thinking" ? [event.delta] : []).join(""),
    errors: events.flatMap((event) => event.type === "error" ? [event.message] : []),
    question: events.findLast((event) => event.type === "question"),
    todos: events.findLast((event) => event.type === "todo")?.items ?? [],
    cost: events.reduce((sum, event) => sum + (event.type === "turn" ? event.costUsd ?? 0 : 0), 0),
    tools: [...tools.entries()],
  };
}
