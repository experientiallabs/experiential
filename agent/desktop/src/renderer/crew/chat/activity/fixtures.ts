import type { RunEvent } from "../../../../shared.js";

type Body = RunEvent extends infer E ? E extends RunEvent ? Omit<E, "seq" | "ts"> : never : never;

/** Events with seq from 1 and timestamps one second apart from `start` (test fixtures). */
export function events(bodies: Body[], start = 1_000_000): RunEvent[] {
  return bodies.map((body, index) => ({ ...body, seq: index + 1, ts: start + index * 1000 }) as RunEvent);
}

export const run = (prompt = "hi"): Body => ({ type: "run_start", runId: "r", model: "m1", prompt, attachments: [], restored: false });
export const end = (status: Extract<RunEvent, { type: "run_end" }>["status"]): Body => ({ type: "run_end", status, turns: 1, costUsd: 0, durationMs: 0 });
export const tool = (id: string, name: string, args: Record<string, unknown> = {}): Body => ({ type: "tool_start", id, name, args });
export const done = (id: string, name: string, output = "ok", isError = false): Body => ({ type: "tool_end", id, name, isError, output, durationMs: 1200 });
export const say = (delta: string): Body => ({ type: "text", delta });
export const fail = (message: string, code?: string): Body => (code ? { type: "error", message, code } : { type: "error", message });
export const call = (stopReason: string): Body => ({ type: "turn", model: "m1", inputTokens: 1, cachedInputTokens: 0, outputTokens: 1, costUsd: 0, durationMs: 1, stopReason });
