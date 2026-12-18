import type { RunEvent } from "../../../../shared.js";
import { delegations } from "../../crew-events.js";

/** What a bar of the trace stands for. */
export type TraceStepKind = "model" | "tool" | "handoff" | "teammate";

/** One bar: a model response, a tool call, a hand-off, or a teammate's work on one task. */
export interface TraceStep {
  id: string;
  kind: TraceStepKind;
  /** A model id (model and teammate steps) or a tool name. */
  label: string;
  start: number;
  end: number;
  inputTokens?: number;
  outputTokens?: number;
  /** 1 credit = 1 cent; absent when the gateway reported no charge. */
  credits?: number;
  error?: boolean;
  /** Still running when the trace was read. */
  open?: boolean;
  /** A teammate's task, or the teammates a hand-off went to. */
  detail?: string;
  /** Tools a teammate used. */
  tools?: string[];
  /** Row inside the lane, so overlapping bars do not cover each other. */
  row: number;
}

/** One lane: the answering bot (`agent` null) or one teammate by its agent name. */
export interface TraceLane { id: string; agent: string | null; rows: number; steps: TraceStep[] }

export interface Trace {
  start: number;
  end: number;
  lanes: TraceLane[];
  credits: number;
  inputTokens: number;
  outputTokens: number;
}

/** A teammate's usage as the subagent tool reports it: "3 model calls, 1,200 in / 300 out tokens, $0.0021; tools: a, b". */
export interface TeammateUsage { calls: number; inputTokens: number; outputTokens: number; costUsd: number; tools: string[] }

const USAGE = /^Usage: (\d+) model calls?, ([\d,]+) in \/ ([\d,]+) out tokens, \$([\d.]+)(?:; tools: (.*))?$/m;
const count = (value: string) => Number(value.replace(/,/g, ""));

/** The usage line of each `## Subagent N:` section of a subagent tool's output, in task order. */
export function teammateUsage(output: string): Array<TeammateUsage | null> {
  return output.split(/^## Subagent \d+: /m).slice(1).map((section) => {
    const match = USAGE.exec(section);
    if (!match) return null;
    return { calls: Number(match[1]), inputTokens: count(match[2]!), outputTokens: count(match[3]!), costUsd: Number(match[4]),
      tools: match[5] ? match[5].split(",").map((tool) => tool.trim()).filter(Boolean) : [] };
  });
}

/** Puts each step on the first row of its lane where it does not overlap an earlier one. */
function stack(steps: Omit<TraceStep, "row">[]): { steps: TraceStep[]; rows: number } {
  const ends: number[] = [];
  const placed = [...steps].sort((a, b) => a.start - b.start || a.end - b.end).map((step) => {
    let row = ends.findIndex((end) => end <= step.start);
    if (row < 0) { row = ends.length; ends.push(step.end); } else ends[row] = step.end;
    return { ...step, row };
  });
  return { steps: placed, rows: Math.max(1, ends.length) };
}

const credits = (costUsd: number | null | undefined) => typeof costUsd === "number" && Number.isFinite(costUsd) && costUsd > 0 ? costUsd * 100 : undefined;

/**
 * A run as lanes of timed steps, from its run events. `now` closes steps that are still running.
 * Model steps end at their `turn` event and last its `durationMs`; tool steps run from `tool_start` to
 * `tool_end`; a subagent call is a hand-off on the lead's lane and one step per task on each teammate's lane.
 */
export function buildTrace(events: readonly RunEvent[], now = Date.now()): Trace {
  const startEvent = events.find((event) => event.type === "run_start");
  const endEvent = events.findLast((event) => event.type === "run_end");
  const first = startEvent?.ts ?? events[0]?.ts ?? now;
  const last = endEvent?.ts ?? (events.length ? Math.max(events.at(-1)!.ts, now) : now);
  const close = (at: number | undefined) => at ?? last;
  const lead: Omit<TraceStep, "row">[] = [];
  const calls = new Map<string, { start: number; end?: number; error: boolean; output: string; name: string }>();
  let inputTokens = 0, outputTokens = 0, total = 0;
  for (const event of events) {
    switch (event.type) {
      case "turn": {
        const charge = credits(event.costUsd);
        const input = event.inputTokens + event.cachedInputTokens;
        inputTokens += input; outputTokens += event.outputTokens; total += charge ?? 0;
        lead.push({ id: `model-${event.seq}`, kind: "model", label: event.model, start: Math.max(first, event.ts - Math.max(0, event.durationMs)), end: event.ts,
          inputTokens: input, outputTokens: event.outputTokens, ...(charge !== undefined ? { credits: charge } : {}) });
        break;
      }
      case "tool_start": calls.set(event.id, { start: event.ts, error: false, output: "", name: event.name }); break;
      case "tool_update": { const call = calls.get(event.id); if (call) call.output = event.output; break; }
      case "tool_end": {
        const call = calls.get(event.id);
        if (call) Object.assign(call, { end: event.ts, error: event.isError, output: event.output });
        break;
      }
      default: break;
    }
  }
  const handed = delegations(events);
  const teammates = new Map<string, Omit<TraceStep, "row">[]>();
  for (const [id, call] of calls) {
    const end = Math.max(call.start, close(call.end));
    const open = call.end === undefined && !endEvent;
    if (call.name !== "subagent") {
      lead.push({ id: `tool-${id}`, kind: "tool", label: call.name, start: call.start, end, ...(call.error ? { error: true } : {}), ...(open ? { open } : {}) });
      continue;
    }
    const tasks = handed.filter((item) => item.callId === id);
    const usage = teammateUsage(call.output);
    lead.push({ id: `handoff-${id}`, kind: "handoff", label: call.name, start: call.start, end, detail: [...new Set(tasks.map((task) => task.agent))].join(", "),
      ...(call.error ? { error: true } : {}), ...(open ? { open } : {}) });
    tasks.forEach((task, index) => {
      const used = usage[index];
      const charge = used ? credits(used.costUsd) : undefined;
      if (used) { inputTokens += used.inputTokens; outputTokens += used.outputTokens; total += charge ?? 0; }
      const lane = teammates.get(task.agent.toLowerCase()) ?? [];
      lane.push({ id: `teammate-${id}-${index}`, kind: "teammate", label: task.model ?? "", start: call.start, end, detail: task.task,
        ...(used ? { inputTokens: used.inputTokens, outputTokens: used.outputTokens, tools: used.tools } : {}),
        ...(charge !== undefined ? { credits: charge } : {}), ...(task.status === "failed" ? { error: true } : {}), ...(open ? { open } : {}) });
      teammates.set(task.agent.toLowerCase(), lane);
    });
  }
  const lanes: TraceLane[] = [{ id: "lead", agent: null, ...stack(lead) }];
  for (const [agent, steps] of teammates) lanes.push({ id: `teammate-${agent}`, agent, ...stack(steps) });
  return { start: first, end: Math.max(last, first + 1), lanes, credits: total, inputTokens, outputTokens };
}

/** Every step of a trace in reading order: lane by lane, then by start. */
export function traceOrder(trace: Trace): TraceStep[] {
  return trace.lanes.flatMap((lane) => [...lane.steps].sort((a, b) => a.start - b.start || a.row - b.row));
}
