import type { CrewAppServices } from "../crew-features/services.js";
import type { CrewFeatureContext } from "../crew-features/types.js";
import { ControlError } from "./control.js";
import { summarizeTurn } from "./transcript.js";

/**
 * Crew's live event feed for `exp-code crew events` and waits that follow a whole workspace: run
 * starts and endings (with the reply, clipped), tool requests that wait for the user, roster
 * changes and deleted conversations. Events are numbered; a client resumes after the last number it
 * saw. The app keeps the newest {@link FEED_SIZE}; a client that fell further behind is told it
 * missed some.
 */
export const eventKinds = ["run.started", "run.ended", "approval.waiting", "roster.changed", "conversation.deleted"] as const;
export type EventKind = typeof eventKinds[number];
export interface CrewEvent {
  seq: number;
  at: number;
  kind: EventKind;
  target?: { kind: "bot" | "channel"; id: string; name: string };
  conversationId?: string;
  runId?: string;
  status?: string;
  reply?: string;
  clipped?: boolean;
  tool?: string;
  question?: string;
}

export const FEED_SIZE = 1000;
export const MAX_FEED_WAIT_MS = 25_000;
const REPLY_CLIP = 1000;
const APPROVAL_POLL_MS = 500;
const MAX_PAGE = 200;

export class EventFeed {
  private readonly events: CrewEvent[] = [];
  private seq = 0;
  private readonly waiters = new Set<() => void>();
  private readonly seenApprovals = new Set<string>();
  private poll: ReturnType<typeof setInterval> | null = null;
  constructor(private readonly ctx: CrewFeatureContext, private readonly app: CrewAppServices, private readonly now: () => number = Date.now) {}

  /** Listens to runs and polls tool requests while any run works. */
  start(): void {
    this.app.listen({
      started: (run) => { this.push({ kind: "run.started", ...this.about(run.conversationId), runId: run.runId }); this.watchApprovals(); },
      ended: (run) => void this.ended(run.conversationId, run.runId, run.status),
      deleted: (conversationId) => this.push({ kind: "conversation.deleted", conversationId }),
    });
  }
  close(): void { if (this.poll) clearInterval(this.poll); this.poll = null; }

  private about(conversationId: string): Pick<CrewEvent, "target" | "conversationId"> {
    const chat = this.ctx.chatFor(conversationId);
    const roster = this.ctx.roster();
    const record = chat?.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : chat ? roster.channels.find((channel) => channel.id === chat.id) : undefined;
    return { conversationId, ...(chat && record ? { target: { kind: chat.kind, id: record.id, name: record.name } } : {}) };
  }

  private async ended(conversationId: string, runId: string, status: string): Promise<void> {
    const turn = (await this.app.history(conversationId).catch(() => [])).find((entry) => entry.id === runId);
    const summary = turn ? summarizeTurn(turn) : null;
    const reply = summary?.reply ?? "";
    this.push({ kind: "run.ended", ...this.about(conversationId), runId, status: summary?.question && status === "complete" ? "needs_input" : status,
      ...(reply ? { reply: reply.slice(0, REPLY_CLIP), ...(reply.length > REPLY_CLIP ? { clipped: true } : {}) } : {}),
      ...(summary?.question ? { question: summary.question.text.slice(0, REPLY_CLIP) } : {}) });
  }

  private watchApprovals(): void {
    if (this.poll) return;
    this.poll = setInterval(() => {
      const active = this.app.activeRuns();
      for (const run of active) {
        for (const request of this.app.approvals(run.conversationId)) {
          if (this.seenApprovals.has(request.id)) continue;
          this.seenApprovals.add(request.id);
          if (this.seenApprovals.size > FEED_SIZE) this.seenApprovals.delete(this.seenApprovals.values().next().value!);
          this.push({ kind: "approval.waiting", ...this.about(run.conversationId), runId: run.runId, tool: request.tool });
        }
      }
      if (!active.length && this.poll) { clearInterval(this.poll); this.poll = null; }
    }, APPROVAL_POLL_MS);
  }

  push(event: Omit<CrewEvent, "seq" | "at">): void {
    this.seq += 1;
    this.events.push({ seq: this.seq, at: this.now(), ...event });
    if (this.events.length > FEED_SIZE) this.events.shift();
    for (const wake of [...this.waiters]) wake();
  }

  /** Nothing runs and nothing waits for the user. */
  settled(): boolean {
    return this.app.activeRuns().length === 0;
  }

  /**
   * Events after `after` (or from `since`, a time in ms), at most `limit`, waiting up to `waitMs`
   * for the first one. `missed` says events between `after` and the oldest kept were dropped.
   */
  async next(params: Record<string, unknown>, signal: AbortSignal): Promise<{ events: CrewEvent[]; last: number; missed: boolean; settled: boolean }> {
    const after = params.after === undefined ? undefined : typeof params.after === "number" && Number.isSafeInteger(params.after) && params.after >= 0 ? params.after : null;
    if (after === null) throw new ControlError("invalid", "after is an event number.");
    const since = params.since === undefined ? undefined : typeof params.since === "number" && Number.isFinite(params.since) ? params.since : null;
    if (since === null) throw new ControlError("invalid", "since is a time in milliseconds.");
    const kinds = params.kinds === undefined ? undefined : Array.isArray(params.kinds) && params.kinds.every((kind) => (eventKinds as readonly unknown[]).includes(kind)) ? params.kinds as EventKind[] : null;
    if (kinds === null) throw new ControlError("invalid", `kinds are some of ${eventKinds.join(", ")}.`);
    // GP-41: only one conversation's events (--thread) or one run's (--job).
    const thread = params.thread === undefined ? undefined : typeof params.thread === "string" && params.thread ? params.thread : (() => { throw new ControlError("invalid", "thread is a conversation id."); })();
    const job = params.job === undefined ? undefined : typeof params.job === "string" && params.job ? params.job : (() => { throw new ControlError("invalid", "job is a run id."); })();
    const narrowed = !!kinds || thread !== undefined || job !== undefined;
    const waitMs = typeof params.waitMs === "number" && params.waitMs > 0 ? Math.min(params.waitMs, MAX_FEED_WAIT_MS) : 0;
    const limit = typeof params.limit === "number" && params.limit >= 1 ? Math.min(Math.floor(params.limit), MAX_PAGE) : MAX_PAGE;
    // Without a starting point a client begins at the present.
    const start = after ?? (since === undefined ? this.seq : (this.events.find((event) => event.at >= since)?.seq ?? this.seq + 1) - 1);
    const pick = () => this.events.filter((event) => event.seq > start && (!kinds || kinds.includes(event.kind))
      && (thread === undefined || event.conversationId === thread) && (job === undefined || event.runId === job)).slice(0, limit);
    let found = pick();
    if (!found.length && waitMs > 0 && !signal.aborted) {
      await new Promise<void>((resolve) => {
        const wake = () => { if (pick().length) finish(); };
        const finish = () => { clearTimeout(timer); this.waiters.delete(wake); signal.removeEventListener("abort", finish); resolve(); };
        const timer = setTimeout(finish, waitMs);
        this.waiters.add(wake);
        signal.addEventListener("abort", finish, { once: true });
      });
      found = pick();
    }
    const oldest = this.events[0]?.seq ?? this.seq + 1;
    const last = found.at(-1)?.seq ?? Math.max(start, narrowed ? this.seq : start);
    return { events: found, last, missed: start + 1 < oldest && this.seq >= oldest, settled: this.settled() };
  }
}
