/** Test helpers: run events of a turn, and in-memory JSON files. */
import type { RunEvent } from "../../../shared.js";
import type { JsonFiles } from "./store.js";

/** A finished turn: the ask, tool calls (name, args, output, failed) and the final reply. */
export function turnEvents(ask: string, calls: { name: string; args: Record<string, unknown>; output?: string; error?: boolean }[], reply = "Done."): RunEvent[] {
  let seq = 0;
  const at = () => ({ seq: ++seq, ts: 1_000 + seq });
  const events: RunEvent[] = [{ ...at(), type: "run_start", runId: "r1", model: "m", prompt: ask, attachments: [], restored: false } as RunEvent];
  calls.forEach((call, index) => {
    events.push({ ...at(), type: "tool_start", id: `t${index}`, name: call.name, args: call.args } as RunEvent);
    events.push({ ...at(), type: "tool_end", id: `t${index}`, output: call.output ?? "ok", isError: call.error === true } as RunEvent);
  });
  events.push({ ...at(), type: "text", delta: reply } as RunEvent);
  events.push({ ...at(), type: "run_end", status: "complete" } as RunEvent);
  return events;
}

export function memoryFiles(): JsonFiles & { data: Map<string, string> } {
  const data = new Map<string, string>();
  return {
    data,
    readJson: async <T>(file: string, fallback: T) => data.has(file) ? JSON.parse(data.get(file)!) as T : fallback,
    writeJson: async (file: string, value: unknown) => { data.set(file, JSON.stringify(value)); },
  };
}
