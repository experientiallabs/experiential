import type { RunEvent } from "../../../../shared.js";

/** Tokens one teammate used, read from the subagent tool's report ("1,200 in / 340 out tokens"). */
export interface HandoffUsage { input: number; output: number; /** Tools the teammate called, in order. */ tools: string[] }

const number = (value: string) => Number(value.replace(/,/g, ""));

/** Per subagent call, the usage of each of its tasks in order (absent until the task reports it). */
export function handoffUsage(events: readonly RunEvent[]): Map<string, (HandoffUsage | undefined)[]> {
  const outputs = new Map<string, string>();
  for (const event of events) {
    if (event.type === "tool_start" && event.name === "subagent") outputs.set(event.id, "");
    else if ((event.type === "tool_update" || event.type === "tool_end") && outputs.has(event.id)) outputs.set(event.id, event.output);
  }
  const result = new Map<string, (HandoffUsage | undefined)[]>();
  for (const [id, output] of outputs) {
    const sections = output.split(/^## Subagent \d+: /m).slice(1);
    result.set(id, sections.map((section) => {
      const match = /^Usage: .*?([\d,]+) in \/ ([\d,]+) out tokens[^;\n]*(?:; tools: (.*))?$/m.exec(section);
      return match ? { input: number(match[1]!), output: number(match[2]!), tools: match[3] ? match[3].split(", ").filter(Boolean) : [] } : undefined;
    }));
  }
  return result;
}

/** "{done}/{total} teammates" when more than one teammate took part. */
export function teammatesBadge(statuses: readonly string[]): string | null {
  if (statuses.length < 2) return null;
  return `${statuses.filter((status) => status === "done").length}/${statuses.length} teammates`;
}
