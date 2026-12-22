/**
 * The decisions log: what the app decided on its own and why, for Diagnostics. Who a channel
 * message was routed to (and how sure the routing model was), pauses, caps reached and approvals.
 * It keeps ids and numbers, never message text, and at most `MAX_DECISIONS` entries.
 */

export const MAX_DECISIONS = 2000;
export type DecisionKind = "route" | "pause" | "resume" | "cap" | "approval";
export interface Decision {
  at: number;
  kind: DecisionKind;
  /** The bot it is about, when one. */
  botId?: string;
  /** The channel it happened in, when one. */
  channelId?: string;
  /** route: how sure the routing model was (0 to 1); everyone: true when it routed to the whole channel. */
  probability?: number;
  everyone?: boolean;
  /** route: why the lead answered instead ("low_confidence", "timeout", ...). */
  fallback?: string;
  /** approval: what the person decided ("allow", "deny", ...). */
  outcome?: string;
}

const KINDS: readonly DecisionKind[] = ["route", "pause", "resume", "cap", "approval"];
const ID = /^[\w-]{1,80}$/;

/** A saved entry, checked at the boundary; null when it is not one. */
export function checkedDecision(value: unknown): Decision | null {
  if (!value || typeof value !== "object") return null;
  const raw = value as Record<string, unknown>;
  if (typeof raw.at !== "number" || !KINDS.includes(raw.kind as DecisionKind)) return null;
  const id = (key: string) => typeof raw[key] === "string" && ID.test(raw[key] as string) ? { [key]: raw[key] as string } : {};
  return {
    at: raw.at, kind: raw.kind as DecisionKind, ...id("botId"), ...id("channelId"), ...id("fallback"), ...id("outcome"),
    ...typeof raw.probability === "number" && raw.probability >= 0 && raw.probability <= 1 ? { probability: raw.probability } : {},
    ...raw.everyone === true ? { everyone: true } : {},
  };
}

export class DecisionLog {
  private entries: Decision[] = [];
  constructor(private readonly changed: (entries: Decision[]) => void = () => {}) {}
  load(value: unknown): void {
    this.entries = Array.isArray(value) ? value.flatMap((entry) => checkedDecision(entry) ?? []).slice(-MAX_DECISIONS) : [];
  }
  record(decision: Omit<Decision, "at">, at = Date.now()): void {
    const entry = checkedDecision({ ...decision, at });
    if (!entry) return;
    this.entries.push(entry);
    if (this.entries.length > MAX_DECISIONS) this.entries.splice(0, this.entries.length - MAX_DECISIONS);
    this.changed(this.list());
  }
  list(): Decision[] { return [...this.entries]; }
}

const csvCell = (text: string) => /[",\n]/.test(text) ? `"${text.replace(/"/g, "\"\"")}"` : text;
/** The log as CSV (`when,kind,bot,detail`), each row's detail as the window reads it. */
export function decisionsCsv(entries: readonly Decision[], name: (botId: string) => string, detail: (entry: Decision) => string): string {
  return ["when,kind,bot,detail", ...entries.map((entry) => [new Date(entry.at).toISOString(), entry.kind, entry.botId ? name(entry.botId) : "", detail(entry)].map(csvCell).join(","))].join("\n") + "\n";
}

/** The app's one log, set by the health feature when it starts; recording before that is dropped. */
let current: DecisionLog | null = null;
export function attachDecisionLog(log: DecisionLog | null): void { current = log; }
export function recordDecision(decision: Omit<Decision, "at">): void { current?.record(decision); }
