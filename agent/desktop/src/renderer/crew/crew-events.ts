import type { RunEvent } from "../../shared.js";
import { withoutRepeats } from "../../../../src/subagent/repeats.js";

export type DelegationStatus = "working" | "done" | "failed";
/** One task a lead handed a teammate through the subagent tool, with the teammate's answer so far. */
export interface Delegation {
  callId: string;
  /** The teammate's agent name, or the task's own label when it named no agent. */
  agent: string;
  task: string;
  model?: string;
  status: DelegationStatus;
  answer: string;
  problem?: string;
}

interface SubagentTask { task?: unknown; agent?: unknown; name?: unknown; model?: unknown }

/** The sections the subagent tool reports, one per task in order: `## Subagent 1: label (model, status)`. */
export function subagentSections(output: string): { model: string; status: string; problem?: string; body: string }[] {
  const parts = output.split(/^## Subagent \d+: /m).slice(1);
  return parts.map((part) => {
    const [head = "", ...rest] = part.split("\n");
    const meta = /\(([^,()]+), ([a-z]+)\)\s*$/.exec(head);
    const lines = rest.join("\n").replace(/\n+Total subagent cost: .*$/s, "").split("\n");
    const usageAt = lines.findIndex((line) => line.startsWith("Usage: "));
    const afterUsage = usageAt >= 0 ? lines.slice(usageAt + 1) : lines;
    const problemLine = afterUsage[0]?.startsWith("Problem: ") ? afterUsage.shift()!.slice("Problem: ".length) : undefined;
    return { model: meta?.[1] ?? "", status: meta?.[2] ?? "", ...(problemLine ? { problem: problemLine } : {}), body: afterUsage.join("\n").trim() };
  });
}

function status(value: string, finished: boolean): DelegationStatus {
  if (value === "done") return "done";
  if (value === "" || value === "pending" || value === "running") return finished ? "failed" : "working";
  return "failed";
}

/** Every delegation in one run, in the order the lead made them. */
export function delegations(events: readonly RunEvent[]): Delegation[] {
  const calls = new Map<string, { tasks: SubagentTask[]; output: string; finished: boolean; failed: boolean }>();
  for (const event of events) {
    if (event.type === "tool_start" && event.name === "subagent") {
      // A task repeated for the same teammate runs once (the runner drops it), so it gets no card.
      const tasks = Array.isArray(event.args.tasks) ? withoutRepeats(event.args.tasks as SubagentTask[]) : [];
      calls.set(event.id, { tasks, output: "", finished: false, failed: false });
    }
    if (event.type !== "tool_update" && event.type !== "tool_end") continue;
    const call = calls.get(event.id);
    if (!call) continue;
    call.output = event.output;
    if (event.type === "tool_end") Object.assign(call, { finished: true, failed: event.isError });
  }
  return [...calls.entries()].flatMap(([callId, call]) => {
    const sections = subagentSections(call.output);
    // A call refused before any subagent started reports one problem for all of its tasks.
    const refusal = call.finished && call.failed && sections.length === 0 ? call.output.trim() : undefined;
    return call.tasks.map((task, index) => {
      const section = sections[index];
      const label = [task.agent, task.name].find((value): value is string => typeof value === "string" && value.trim() !== "")?.trim() ?? `task ${index + 1}`;
      const problem = refusal ?? section?.problem;
      return {
        callId, agent: label, task: typeof task.task === "string" ? task.task : "",
        ...(section?.model || typeof task.model === "string" ? { model: section?.model || task.model as string } : {}),
        status: refusal ? "failed" : status(section?.status ?? "", call.finished),
        answer: section?.body ?? "",
        ...(problem ? { problem } : {}),
      };
    });
  });
}
