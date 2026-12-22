import { createHash } from "node:crypto";
import type { CrewChat } from "../../shared.js";

/**
 * The health scan: what went wrong in the last half hour of bot work, as a short list of issues the
 * person can open. It reads only facts about runs (tool names, counts, how a run ended, credits):
 * never message text, tool arguments or output. A failing tool call is known by its signature, the
 * tool's name and a hash of its arguments with numbers and long strings evened out, so the same call
 * made again with a new timestamp still counts as the same call.
 */

export const SCAN_WINDOW_MS = 30 * 60_000;
/** The same failing call this many times in one run is a retry loop. */
export const RETRY_LOOP = 3;
/** A run that cost at least this many credits (1 credit = 1 cent). */
export const COSTLY_CREDITS = 100;
/** The issues kept, newest first. */
export const MAX_ISSUES = 300;

export type IssueKind = "retry_loop" | "repeat_failure" | "stopped" | "costly";
export interface RunFacts {
  runId: string;
  conversationId: string;
  chat: CrewChat;
  startedAt: number;
  endedAt?: number;
  status?: string;
  credits: number;
  /** Failed calls by signature: the tool's name and how many times it failed in this run. */
  failures: Record<string, { tool: string; count: number }>;
}
export interface HealthIssue {
  /** Stable for the same finding, so a second scan never adds it twice. */
  id: string;
  kind: IssueKind;
  at: number;
  chat: CrewChat;
  conversationId: string;
  runId: string;
  tool?: string;
  count?: number;
  status?: string;
  credits?: number;
}

const even = (value: unknown): unknown => {
  if (typeof value === "number") return 0;
  if (typeof value === "string") return value.replace(/\d+/g, "#").slice(0, 80);
  if (Array.isArray(value)) return value.map(even);
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value as Record<string, unknown>).sort(([a], [b]) => a.localeCompare(b)).map(([key, entry]) => [key, even(entry)]));
  return value;
};
/** A failing call's signature: `<tool>:<hash of its evened-out arguments>`. */
export function failureSignature(tool: string, args: unknown): string {
  return `${tool}:${createHash("sha256").update(JSON.stringify(even(args) ?? null)).digest("hex").slice(0, 12)}`;
}

const sameChat = (a: CrewChat, b: CrewChat) => a.kind === b.kind && a.id === b.id;

/**
 * Finds the issues in runs that ended within the window before `now`, adds the ones not already in
 * `known`, and returns the list (newest first, capped) with how many were new.
 */
export function scanRuns(runs: readonly RunFacts[], known: readonly HealthIssue[], now = Date.now()): { issues: HealthIssue[]; added: number } {
  const recent = runs.filter((run) => run.endedAt !== undefined && now - run.endedAt <= SCAN_WINDOW_MS);
  const found: HealthIssue[] = [];
  const base = (run: RunFacts) => ({ at: run.endedAt!, chat: run.chat, conversationId: run.conversationId, runId: run.runId });
  for (const run of recent) {
    for (const [signature, failure] of Object.entries(run.failures)) {
      if (failure.count >= RETRY_LOOP) found.push({ id: `retry_loop:${run.runId}:${signature}`, kind: "retry_loop", ...base(run), tool: failure.tool, count: failure.count });
    }
    if (run.status === "error" || run.status === "limit" || run.status === "interrupted") found.push({ id: `stopped:${run.runId}`, kind: "stopped", ...base(run), status: run.status });
    if (run.credits >= COSTLY_CREDITS) found.push({ id: `costly:${run.runId}`, kind: "costly", ...base(run), credits: Math.round(run.credits) });
  }
  // The same failing call again in another run of the same chat.
  const bySignature = new Map<string, RunFacts[]>();
  for (const run of recent) for (const signature of Object.keys(run.failures)) bySignature.set(signature, [...bySignature.get(signature) ?? [], run]);
  for (const [signature, list] of bySignature) {
    const latest = list.reduce((a, b) => (a.endedAt! >= b.endedAt! ? a : b));
    const same = list.filter((run) => sameChat(run.chat, latest.chat));
    if (same.length >= 2) found.push({ id: `repeat_failure:${latest.runId}:${signature}`, kind: "repeat_failure", ...base(latest), tool: latest.failures[signature]!.tool, count: same.length });
  }
  const seen = new Set(known.map((issue) => issue.id));
  const fresh = found.filter((issue) => !seen.has(issue.id));
  const issues = [...fresh, ...known].sort((a, b) => b.at - a.at).slice(0, MAX_ISSUES);
  return { issues, added: fresh.length };
}
