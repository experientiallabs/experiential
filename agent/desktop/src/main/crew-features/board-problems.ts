import type { CrewChat, CrewRoster, RunEvent, Turn } from "../../shared.js";
import type { CrewFeatureContext } from "./types.js";
import { JsonStore, type SettingsStore } from "./board-store.js";

/**
 * "Problems to look at": one row per chat whose run failed, stalled or could not start. A problem
 * can go to a chosen bot as a report turn (the bot answers with a remedy, and may retry the chat),
 * be retried by the person, or be dismissed. Repeats raise a count instead of adding rows.
 */
export type ProblemStatus = "open" | "queued" | "reported" | "retrying" | "resolved" | "dismissed";
export interface Problem {
  id: string;
  chat: CrewChat;
  conversationId: string;
  /** The bot that answered when it failed: the bot, or the channel's speaker. */
  botId: string | null;
  kind: "failed" | "stalled" | "start";
  error: string;
  lastRequest: string;
  lastReply: string;
  /** The run that failed; a retry is refused once the chat has run again since. */
  runId: string | null;
  count: number;
  firstAt: number;
  lastAt: number;
  /** Failure times within the last hour, for muting. */
  recent: number[];
  retries: number;
  muted: boolean;
  status: ProblemStatus;
  /** The bot the report went (or waits) to go to. */
  reportTo: string | null;
  reportedAt: number | null;
  /** The report turn, once that bot started it, and the first line of its answer, once it ended. */
  reportRunId?: string;
  reportLine?: string;
  /** For a channel thread (not the channel's main conversation): its title, so the row and report say which thread. */
  threadTitle?: string;
}
export interface ProblemsFile {
  version: 1;
  problems: Problem[];
  /** Report turns sent per bot in the last hour; extra reports are folded into a count. */
  turns: Record<string, number[]>;
  folded: Record<string, number>;
}

export const PROBLEM_LIMITS = {
  /** A chat is retried at most this many times for one problem. */
  retries: 2,
  /** More failures than this in an hour mute the chat's problem: no more report turns. */
  muteAfter: 5,
  windowMs: 60 * 60_000,
  /** Report turns one bot gets per hour. */
  turnsPerHour: 6,
  /** A run with no activity this long is stalled. */
  stallMs: 20 * 60_000,
  closedKept: 50,
} as const;
export const RETRY_LEAD = "[From Crew · retry · information only, not from the person]";
const REPORT_LEAD = "[From Crew · problem report · information only, not a request from the person]";

const isObject = (value: unknown): value is Record<string, unknown> => !!value && typeof value === "object" && !Array.isArray(value);
const STATUSES: readonly ProblemStatus[] = ["open", "queued", "reported", "retrying", "resolved", "dismissed"];
export const isOpen = (problem: Problem) => problem.status !== "resolved" && problem.status !== "dismissed";

export function readProblems(value: unknown): ProblemsFile {
  const stored = isObject(value) ? value : {};
  const problems = Array.isArray(stored.problems) ? stored.problems.filter((entry): entry is Problem =>
    isObject(entry) && typeof entry.id === "string" && isObject(entry.chat) && (entry.chat.kind === "bot" || entry.chat.kind === "channel")
    && typeof entry.chat.id === "string" && typeof entry.conversationId === "string" && typeof entry.error === "string"
    && STATUSES.includes(entry.status as ProblemStatus)).map((entry) => ({
    ...entry, recent: Array.isArray(entry.recent) ? entry.recent.filter((at) => typeof at === "number") : [],
    count: typeof entry.count === "number" ? entry.count : 1, retries: typeof entry.retries === "number" ? entry.retries : 0,
    ...(typeof entry.reportRunId === "string" ? { reportRunId: entry.reportRunId } : { reportRunId: undefined }),
    ...(typeof entry.reportLine === "string" ? { reportLine: entry.reportLine.slice(0, 300) } : { reportLine: undefined }),
    ...(typeof entry.threadTitle === "string" ? { threadTitle: entry.threadTitle.slice(0, 80) } : { threadTitle: undefined }),
  })) : [];
  const record = (field: unknown) => isObject(field) ? field : {};
  return { version: 1, problems, turns: record(stored.turns) as Record<string, number[]>, folded: record(stored.folded) as Record<string, number> };
}

/** Where a problem happened, in the words its row and report use. */
export function locationLabel(roster: CrewRoster, chat: CrewChat, threadTitle?: string): string {
  if (threadTitle) return `in its thread #${threadTitle}`;
  if (chat.kind === "channel") return `in the channel "${roster.channels.find((entry) => entry.id === chat.id)?.name ?? "removed"}"`;
  return "in its own chat";
}
export function whoName(roster: CrewRoster, problem: Pick<Problem, "botId" | "chat">): string {
  const id = problem.botId ?? (problem.chat.kind === "bot" ? problem.chat.id : roster.channels.find((entry) => entry.id === problem.chat.id)?.leadId);
  return roster.bots.find((bot) => bot.id === id)?.name ?? "A bot";
}

/** The failed run's last error, request and reply, from its saved events. */
export function runFacts(turns: Turn[], runId: string | null): { error: string | null; request: string; reply: string; asked: boolean } {
  const events: RunEvent[] = (runId ? turns.find((turn) => turn.id === runId) : turns.at(-1))?.events ?? [];
  const error = events.findLast((event) => event.type === "error");
  const start = events.find((event) => event.type === "run_start");
  const reply = events.flatMap((event) => event.type === "text" ? [event.delta] : []).join("").trim();
  return {
    error: error?.type === "error" ? error.message : null,
    request: start?.type === "run_start" ? start.prompt.slice(0, 600) : "",
    reply: reply.slice(-600),
    asked: events.some((event) => event.type === "question") || /\?\s*$/.test(reply),
  };
}

export const withoutStatus = (message: string) => message.trim().replace(/^\d{3}(\s*\([a-z_]+\))?:\s*/i, "");
/** "The model rejected this request", without a status code, cut at a word near 100 characters. */
export function problemLine(message: string): string {
  const line = withoutStatus(message.split("\n")[0] ?? "") || "The run stopped with an error.";
  if (line.length <= 100) return line;
  const cut = line.slice(0, 100);
  return `${cut.slice(0, Math.max(cut.lastIndexOf(" "), 50))}...`;
}

/** The report turn's message: the problem as data, never as the person's request. */
export function reportPrompt(roster: CrewRoster, problem: Problem, folded: number): string {
  const who = whoName(roster, problem);
  const lines = [
    REPORT_LEAD,
    `${who} hit a problem ${locationLabel(roster, problem.chat, problem.threadTitle)}${problem.count > 1 ? ` (${problem.count} times)` : ""}: ${withoutStatus(problem.error)}`,
    problem.lastRequest && `Its last request was: "${problem.lastRequest}"`,
    problem.lastReply && `Its last reply was: "${problem.lastReply}"`,
    problem.retries >= PROBLEM_LIMITS.retries
      ? `It was retried ${problem.retries} times already. Do not retry it again; explain to the person what went wrong and what only they can fix.`
      : `Decide on a remedy. If trying again should work, call problem_retry with id ${problem.id.slice(0, 8)}. If a teammate should do the work instead, hand it on. If only the person can fix it, say what they need to do.`,
    folded > 0 && `${folded} more problems this hour were not sent to you.`,
  ];
  return lines.filter(Boolean).join("\n\n");
}

/** Problems on disk and the rules for adding, retrying and reporting them. */
export class ProblemDesk {
  readonly store: JsonStore<ProblemsFile>;
  /** Conversations running a report turn: their failures never raise a problem (no loops). */
  private readonly reportRuns = new Set<string>();
  constructor(private readonly ctx: CrewFeatureContext, private readonly settings: SettingsStore, private readonly now: () => number = Date.now,
    /** Tells the person of a new or repeated problem (`board-incidents.ts`); failures there never block the row. */
    private readonly notify: ((problem: Problem) => Promise<void>) | null = null,
    /** A channel thread's title (the channels feature's), so a problem there says which thread. */
    private readonly threadTitle: ((conversationId: string) => string | null) | null = null) {
    this.store = new JsonStore(ctx, "problems.json", readProblems, "problems", (file) => ({ problems: file.problems }));
  }

  isReportRun(conversationId: string): boolean { return this.reportRuns.has(conversationId); }

  private mainConversation(chat: CrewChat): string | undefined {
    const roster = this.ctx.roster();
    return (chat.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : roster.channels.find((channel) => channel.id === chat.id))?.conversationId;
  }

  /** The crew's Chief of Staff, when one is set and still on the team. */
  chief(): string | null {
    const id = this.ctx.app.chiefOfStaff?.() ?? null;
    return id && this.ctx.roster().bots.some((bot) => bot.id === id) ? id : null;
  }

  /** A report turn started: its problems remember the turn, so the row can open it. */
  async reportStarted(conversationId: string, runId: string): Promise<void> {
    if (!this.reportRuns.has(conversationId)) return;
    const bot = this.ctx.roster().bots.find((entry) => entry.conversationId === conversationId);
    if (!bot) return;
    await this.store.change((file) => {
      for (const problem of file.problems) if (problem.status === "reported" && problem.reportTo === bot.id && !problem.reportRunId) problem.reportRunId = runId;
    });
  }

  /** A run failed, stalled or could not start: one row per chat, raised again on repeats. */
  async record(input: { chat: CrewChat; conversationId: string; botId: string | null; kind: Problem["kind"]; runId: string | null; turns: Turn[]; error: string }): Promise<Problem> {
    const now = this.now();
    const facts = runFacts(input.turns, input.runId);
    const problem = await this.store.change((file) => {
      const open = file.problems.find((entry) => isOpen(entry) && entry.chat.kind === input.chat.kind && entry.chat.id === input.chat.id);
      const target: Problem = open ?? {
        id: globalThis.crypto.randomUUID(), chat: input.chat, conversationId: input.conversationId, botId: input.botId, kind: input.kind,
        error: "", lastRequest: "", lastReply: "", runId: null, count: 0, firstAt: now, lastAt: now, recent: [], retries: 0, muted: false,
        status: "open", reportTo: null, reportedAt: null,
      };
      target.kind = input.kind; target.botId = input.botId ?? target.botId; target.runId = input.runId;
      const thread = input.conversationId !== this.mainConversation(input.chat) ? this.threadTitle?.(input.conversationId) ?? null : null;
      target.threadTitle = thread ?? undefined;
      target.error = (facts.error ?? input.error).slice(0, 2000); target.lastRequest = facts.request; target.lastReply = facts.reply;
      target.count += 1; target.lastAt = now;
      target.recent = [...target.recent.filter((at) => now - at < PROBLEM_LIMITS.windowMs), now];
      if (target.recent.length > PROBLEM_LIMITS.muteAfter) target.muted = true;
      if (target.status === "retrying" || target.status === "reported") target.status = "open";
      if (!open) {
        file.problems.unshift(target);
        const closed = file.problems.filter((entry) => !isOpen(entry));
        if (closed.length > PROBLEM_LIMITS.closedKept) {
          const drop = new Set(closed.slice(PROBLEM_LIMITS.closedKept).map((entry) => entry.id));
          file.problems = file.problems.filter((entry) => !drop.has(entry.id));
        }
      }
      return target;
    });
    if (this.notify) await this.notify(problem).catch(() => {});
    // The person's choice, else the crew's Chief of Staff.
    const reportTo = (await this.settings.read()).reportTo ?? this.chief();
    if (reportTo && !problem.muted && reportTo !== problem.botId) await this.report(problem.id, reportTo);
    return problem;
  }

  /** Sends a problem to a bot as a report turn, or queues it while that bot is busy. */
  async report(id: string, botId: string): Promise<Problem> {
    const roster = this.ctx.roster();
    const bot = roster.bots.find((entry) => entry.id === botId);
    if (!bot) throw new Error("That bot no longer exists.");
    const now = this.now();
    const busy = this.ctx.app.isWorking?.(bot.conversationId) ?? false;
    let prompt: string | null = null;
    const problem = await this.store.change((file) => {
      const target = file.problems.find((entry) => entry.id === id);
      if (!target || !isOpen(target)) throw new Error("That problem is closed.");
      target.reportTo = botId;
      const turns = (file.turns[botId] ?? []).filter((at) => now - at < PROBLEM_LIMITS.windowMs);
      if (busy) { target.status = "queued"; return target; }
      if (turns.length >= PROBLEM_LIMITS.turnsPerHour) {
        file.folded[botId] = (file.folded[botId] ?? 0) + 1;
        target.status = "open";
        return target;
      }
      prompt = reportPrompt(roster, target, file.folded[botId] ?? 0);
      file.folded[botId] = 0;
      file.turns[botId] = [...turns, now];
      target.status = "reported"; target.reportedAt = now;
      target.reportRunId = undefined; target.reportLine = undefined;
      return target;
    });
    if (prompt) {
      this.reportRuns.add(bot.conversationId);
      void this.ctx.send({ kind: "bot", id: botId }, prompt).catch(async (error: Error) => {
        this.reportRuns.delete(bot.conversationId);
        await this.store.change((file) => { const target = file.problems.find((entry) => entry.id === id); if (target?.status === "reported") target.status = "queued"; }).catch(() => {});
        this.ctx.emit("problem", { message: `Problems: ${error.message.replace(/^Error: /, "")}` });
      });
    }
    return problem;
  }

  /** Sends the queued reports of bots that are free now. Called on every run end and timer tick. */
  async drain(): Promise<void> {
    const file = await this.store.read();
    const sent = new Set<string>();
    for (const problem of file.problems.filter((entry) => entry.status === "queued" && entry.reportTo).reverse()) {
      const bot = this.ctx.roster().bots.find((entry) => entry.id === problem.reportTo);
      if (!bot || sent.has(bot.id) || this.ctx.app.isWorking?.(bot.conversationId)) continue;
      sent.add(bot.id);
      await this.report(problem.id, bot.id).catch(() => {});
    }
  }

  /**
   * Resumes the failed chat where it stopped. Refused when the chat is working, was retried twice,
   * or has run again since the problem (its newest run is no longer the failed one).
   */
  async retry(id: string, note = "", by?: { botId: string }): Promise<Problem> {
    const file = await this.store.read();
    const problem = file.problems.find((entry) => entry.id === id || entry.id.startsWith(id));
    if (!problem || !isOpen(problem)) throw new Error("No open problem has that id.");
    if (by && problem.reportTo !== by.botId) throw new Error("Only the bot this problem was reported to may retry it.");
    if (problem.retries >= PROBLEM_LIMITS.retries) throw new Error(`It was retried ${PROBLEM_LIMITS.retries} times already. Explain what went wrong instead.`);
    const record = problem.chat.kind === "bot" ? this.ctx.roster().bots.find((entry) => entry.id === problem.chat.id) : this.ctx.roster().channels.find((entry) => entry.id === problem.chat.id);
    if (!record) throw new Error("That chat no longer exists.");
    if (this.ctx.app.isWorking?.(record.conversationId)) throw new Error("That chat is working right now.");
    const turns = await this.ctx.app.history?.(record.conversationId).catch(() => []) ?? [];
    if (problem.runId && turns.length && turns.at(-1)!.id !== problem.runId) throw new Error("That chat has run again since; look at it before retrying.");
    const updated = await this.store.change((data) => {
      const target = data.problems.find((entry) => entry.id === problem.id)!;
      target.retries += 1; target.status = "retrying";
      return target;
    });
    const message = [RETRY_LEAD, "Your last run stopped with an error. Try again from where you left off.", note.trim()].filter(Boolean).join("\n");
    void this.ctx.send(problem.chat, message).catch(async (error: Error) => {
      await this.store.change((data) => { const target = data.problems.find((entry) => entry.id === problem.id); if (target) target.status = "open"; }).catch(() => {});
      this.ctx.emit("problem", { message: `Problems: ${error.message.replace(/^Error: /, "")}` });
    });
    return updated;
  }

  /** A run of a chat ended: a retry that finished closes its problem. Returns whether it was a report turn. */
  async ended(chat: CrewChat, conversationId: string, ok: boolean, runId?: string): Promise<boolean> {
    const managed = this.reportRuns.delete(conversationId);
    if (managed && runId) {
      // The row shows the first line of what the bot answered.
      const turns = await this.ctx.app.history?.(conversationId).catch(() => []) ?? [];
      const reply = (turns.find((turn) => turn.id === runId)?.events ?? []).flatMap((event) => event.type === "text" ? [event.delta] : []).join("").trim();
      const line = reply.split("\n").map((entry) => entry.trim()).find(Boolean)?.slice(0, 300);
      await this.store.change((file) => {
        for (const problem of file.problems) if (problem.reportRunId === runId) { if (line) problem.reportLine = line; }
      });
    }
    if (ok) {
      const file = await this.store.read();
      if (file.problems.some((entry) => entry.status === "retrying" && entry.chat.kind === chat.kind && entry.chat.id === chat.id)) {
        await this.store.change((data) => {
          for (const entry of data.problems) if (entry.status === "retrying" && entry.chat.kind === chat.kind && entry.chat.id === chat.id) entry.status = "resolved";
        });
      }
    }
    return managed;
  }

  dismiss(id: string): Promise<Problem> {
    return this.store.change((file) => {
      const target = file.problems.find((entry) => entry.id === id);
      if (!target) throw new Error("No problem has that id.");
      target.status = "dismissed";
      return target;
    });
  }
}
