import type { RunEndStatus, RunEvent } from "../../../../src/runner/protocol.js";
import type { CrewChat } from "../../shared.js";
import type { ApprovalLevel } from "../../crew-chat-cards-types.js";
import {
  admit, advance, type Admission, type Assignment, type AssignmentLimits, type AssignmentStatus, DEFAULT_LIMITS,
  describe, handOffTasks, isTerminal, normalizeTask, replay, sameTasks,
} from "./assignments-model.js";

export type { Assignment };

/** The lead's run a hand-off belongs to, as the feature knows it from the run's plan. */
export interface HandOffRun {
  chat: CrewChat;
  conversationId: string;
  runId: string;
  requester: { botId: string; name: string };
  /** Teammates by agent name, when the run is a channel's. */
  teammates: { botId: string; name: string; agent: string }[] | null;
  /**
   * The requester's approval level, which its teammates work under. Only at `full` may it answer a
   * teammate's question itself; below that the question goes to the person.
   */
  requesterLevel?: ApprovalLevel;
}

/** What the book needs from the app. Injected so the invariants run without Electron. */
export interface BookHost {
  read(): Promise<unknown>;
  write(value: unknown): Promise<void>;
  /** Stops a conversation's run (a time limit ran out). */
  stop(conversationId: string): Promise<void>;
  changed(conversationId: string): void;
  report(problem: string): void;
  now(): number;
  id(): string;
  limits?: Partial<AssignmentLimits>;
}

const KEEP_DAYS = 30;
const KEEP_RECORDS = 500;

/** One section of the subagent tool's output: `## Subagent N: label (model, status)`. */
export interface ToolSection { model: string; status: string; problem?: string; question?: string; defaultAnswer?: string; body: string }

export function toolSections(output: string): ToolSection[] {
  return output.split(/^## Subagent \d+: /m).slice(1).map((part) => {
    const [head = "", ...rest] = part.split("\n");
    const meta = /\(([^,()]+), ([a-z_]+)\)\s*$/.exec(head);
    const lines = rest.join("\n").replace(/\n+(A subagent needs an answer[^\n]*\n+)?Total subagent cost: .*$/s, "").split("\n");
    const usageAt = lines.findIndex((line) => line.startsWith("Usage: "));
    const after = usageAt >= 0 ? lines.slice(usageAt + 1) : lines;
    const take = (prefix: string) => after[0]?.startsWith(prefix) ? after.shift()!.slice(prefix.length) : undefined;
    const problem = take("Problem: ");
    const question = take("Question: ");
    const defaultAnswer = question === undefined ? undefined : take("Default: ");
    return { model: meta?.[1] ?? "", status: meta?.[2] ?? "", ...(problem ? { problem } : {}), ...(question ? { question } : {}), ...(defaultAnswer ? { defaultAnswer } : {}), body: after.join("\n").trim() };
  });
}

/**
 * Every hand-off, persisted with its history, and the rules around it: admission before a call
 * runs, progress from the run's events, the cascade when the lead's run ends, the restart policy,
 * budgets and clocks, and a report that reaches the requester exactly once.
 */
export class AssignmentBook {
  private records: Assignment[] = [];
  private writing: Promise<void> = Promise.resolve();
  /** Admission batches waiting for their call to start: conversation, then batches in order. */
  private batches = new Map<string, Assignment[][]>();
  private calls = new Map<string, Assignment[]>();
  /** Calls the run's events started before their review reached the book, by run: the review then admits them as they are. */
  private unreviewed = new Map<string, Assignment[][]>();
  /** Why the app stopped a run itself, so its cascade names it. */
  private stopping = new Map<string, string>();
  /** Reports handed to a conversation's next run, marked reported once it starts. */
  private offered = new Map<string, string[]>();
  readonly limits: AssignmentLimits;
  constructor(private readonly host: BookHost) {
    this.limits = { ...DEFAULT_LIMITS, ...host.limits };
  }

  all(): readonly Assignment[] { return this.records; }
  get(id: string): Assignment | undefined { return this.records.find((record) => record.id === id); }
  forConversation(conversationId: string): Assignment[] { return this.records.filter((record) => record.conversationId === conversationId); }

  /** Loads the saved records and applies the restart policy: nothing that was running runs again. */
  async load(): Promise<void> {
    const saved = await this.host.read();
    const list = Array.isArray((saved as { records?: unknown })?.records) ? (saved as { records: Assignment[] }).records : [];
    this.records = list.filter((record) => record && typeof record.id === "string" && Array.isArray(record.events));
    const now = this.host.now();
    let changed = false;
    for (const record of this.records) {
      // The history is the truth; a record whose row drifted from it is rebuilt.
      const status = replay(record.events);
      if (status !== record.status) { record.status = status; changed = true; }
      if (isTerminal(record.status) || record.status === "waiting") continue;
      // The app quit while it was queued or working. It is never re-run silently: it fails as
      // interrupted and is reported to its requester at its next run.
      changed = advance(record, record.status === "needs_input" ? "waiting" : "failed", now, record.status === "needs_input" ? {} : { outcome: "interrupted", problem: "The app closed while this was running." }) || changed;
      if (record.status === "failed") record.reported = false;
    }
    if (changed) await this.persist();
  }

  private persist(): Promise<void> {
    const now = this.host.now();
    const cutoff = now - KEEP_DAYS * 24 * 60 * 60_000;
    // Open and unreported records always stay; of the rest, the most recent ones.
    const settled = this.records.filter((record) => isTerminal(record.status) && record.reported).sort((a, b) => (b.endedAt ?? 0) - (a.endedAt ?? 0));
    const dropped = new Set(settled.filter((record, index) => index >= KEEP_RECORDS || (record.endedAt ?? record.createdAt) < cutoff));
    if (dropped.size) this.records = this.records.filter((record) => !dropped.has(record));
    const snapshot = JSON.parse(JSON.stringify({ version: 1, records: this.records })) as unknown;
    const write = this.writing.then(() => this.host.write(snapshot));
    this.writing = write.catch((error: Error) => this.host.report(`Assignments could not be saved: ${error.message}`));
    return this.writing;
  }
  private touch(conversationIds: Iterable<string>): Promise<void> {
    for (const id of new Set(conversationIds)) this.host.changed(id);
    return this.persist();
  }

  /**
   * A subagent call about to run (before the user's first-use approval). Returns the refusal the
   * lead reads, or admits the call's tasks as queued records.
   */
  async review(run: HandOffRun, tool: string, args: Record<string, unknown>): Promise<Admission> {
    if (tool !== "subagent") return { ok: true };
    const tasks = handOffTasks(args);
    // The run's log was read up to this call first (its start included): the call is already on record.
    const early = this.unreviewed.get(run.runId) ?? [];
    const recorded = early.findIndex((batch) => sameTasks(batch, tasks));
    if (recorded >= 0) { early.splice(recorded, 1); return { ok: true }; }
    const byAgent = new Map(run.teammates?.map((bot) => [bot.agent, bot]));
    const assignees = tasks.map((task) => {
      const bot = task.agent ? byAgent.get(task.agent.toLowerCase()) : undefined;
      return { task: task.task, answer: task.answer, assignee: { botId: bot?.botId ?? null, name: bot?.name ?? task.agent ?? task.name ?? "Helper", agent: task.agent } };
    });
    // A lead answering its teammate's question in the run where it was asked decides for the person: only at Full access.
    const level = run.requesterLevel ?? "full";
    if (level !== "full") {
      const decided = assignees.find(({ answer, assignee }) => answer && this.records.some((record) => record.conversationId === run.conversationId && record.runId === run.runId
        && record.status === "needs_input" && (record.assignee.botId ?? record.assignee.name) === (assignee.botId ?? assignee.name)));
      if (decided) return { ok: false, reason: questionGoesToPerson(run.requester.name, decided.assignee.name, level) };
    }
    const runCount = this.records.filter((record) => record.runId === run.runId).length;
    const verdict = admit({ chat: run.chat, conversationId: run.conversationId, runId: run.runId, requester: run.requester, depth: 0, tasks: assignees,
      teammates: run.teammates ? run.teammates.map((bot) => bot.agent) : null }, this.records, runCount, this.limits);
    if (!verdict.ok) return verdict;
    const now = this.host.now();
    const batch = assignees.map(({ task, answer, assignee }, index): Assignment => {
      // Handing a task back to a teammate whose question waits here continues that assignment: the user's
      // answer (waiting), or the lead's own answer in the run where the question came (needs_input).
      const parent = this.records.find((record) => record.conversationId === run.conversationId
        && (record.status === "waiting" || (record.status === "needs_input" && answer !== null && record.runId === run.runId))
        && (record.assignee.botId ?? record.assignee.name) === (assignee.botId ?? assignee.name));
      const record: Assignment = {
        id: `as-${this.host.id()}`, rootId: run.runId, parentId: parent?.id ?? null, depth: 1, origin: "person",
        chat: run.chat, conversationId: run.conversationId, runId: run.runId, callId: null, index,
        requester: run.requester, assignee, task, key: normalizeTask(task), status: "queued", createdAt: now, reported: false,
        events: [{ at: now, status: "queued" }],
      };
      const answeredBy = parent?.status === "needs_input" ? `answered by ${run.requester.name}` : "answered";
      if (parent && advance(parent, "done", now, { outcome: `${answeredBy}; continued as ${record.id}` })) parent.reported = true;
      return record;
    });
    this.records.push(...batch);
    const queue = this.batches.get(run.conversationId) ?? [];
    queue.push(batch);
    this.batches.set(run.conversationId, queue);
    await this.touch([run.conversationId]);
    return { ok: true };
  }

  /** A run's new events: subagent calls starting, progressing and ending. */
  async events(run: HandOffRun | null, conversationId: string, runId: string, events: readonly RunEvent[]): Promise<void> {
    let changed = false;
    const now = this.host.now();
    for (const event of events) {
      if (event.type === "tool_start" && event.name === "subagent") {
        const tasks = handOffTasks(event.args);
        const queue = this.batches.get(conversationId) ?? [];
        const at = queue.findIndex((batch) => batch[0]?.runId === runId && sameTasks(batch, tasks));
        let batch = at >= 0 ? queue.splice(at, 1)[0]! : null;
        if (!batch && run && tasks.length) {
          // No review reached the book yet (the call skipped it, or its review comes after the log was read up to it): record it now.
          await this.review(run, "subagent", event.args);
          const latest = this.batches.get(conversationId) ?? [];
          batch = latest.pop() ?? null;
          if (batch) this.unreviewed.set(runId, [...this.unreviewed.get(runId) ?? [], batch]);
        }
        if (!batch) continue;
        for (const record of batch) { record.callId = event.id; advance(record, "working", now); }
        this.calls.set(event.id, batch);
        changed = true;
      }
      if (event.type !== "tool_update" && event.type !== "tool_end") continue;
      const batch = this.calls.get(event.id);
      if (!batch) continue;
      const sections = toolSections(event.output);
      if (event.type === "tool_end" && !sections.length) {
        // Refused or declined before any teammate started.
        const declined = /declined/i.test(event.output);
        for (const record of batch) {
          changed = advance(record, declined ? "cancelled" : "failed", now, declined ? { outcome: "declined" } : { outcome: "refused", problem: event.output.trim().slice(0, 500) }) || changed;
          record.reported = true;
        }
      } else {
        batch.forEach((record, index) => {
          const section = sections[index];
          if (!section) {
            if (event.type === "tool_end") { changed = advance(record, "failed", now, { outcome: "no answer" }) || changed; record.reported = true; }
            return;
          }
          const next = sectionStatus(section.status, event.type === "tool_end");
          const patch = { ...(section.model ? { model: section.model } : {}),
            ...(next === "done" ? { result: section.body } : {}),
            ...(next === "needs_input" ? { question: section.question ?? "", ...(section.defaultAnswer ? { defaultAnswer: section.defaultAnswer } : {}), result: section.body, outcome: "asked the user" } : {}),
            ...(next === "failed" ? { problem: section.problem ?? "It could not finish.", outcome: section.status === "limit" ? "turn limit" : "error" } : {}),
            ...(next === "cancelled" ? { outcome: "stopped" } : {}) };
          if (record.status !== next) changed = advance(record, next, now, patch) || changed;
          // The teammate's answer (or question) reached the lead inside its own run.
          if (event.type === "tool_end" && !record.reported) { record.reported = true; changed = true; }
        });
      }
      if (event.type === "tool_end") this.calls.delete(event.id);
    }
    if (changed) await this.touch([conversationId]);
  }

  /** A lead's run started: the reports its instructions carried are delivered now, once. */
  async runStarted(conversationId: string): Promise<void> {
    const ids = this.offered.get(conversationId);
    this.offered.delete(conversationId);
    if (!ids?.length) return;
    const now = this.host.now();
    for (const record of this.records) if (ids.includes(record.id) && !record.reported) {
      record.reported = true;
      record.events.push({ at: now, status: record.status, note: "reported" });
    }
    await this.touch([conversationId]);
  }

  /** The cascade when the lead's run ends: nothing it started stays open. */
  async runEnded(conversationId: string, runId: string, status: RunEndStatus): Promise<void> {
    const now = this.host.now();
    const why = this.stopping.get(runId);
    this.stopping.delete(runId);
    this.batches.delete(conversationId);
    this.unreviewed.delete(runId);
    let changed = false;
    for (const record of this.records) {
      if (record.conversationId !== conversationId || isTerminal(record.status)) continue;
      if (record.runId !== runId) {
        // A question from an earlier run that this finished run did not hand back is dropped.
        if (record.status === "waiting" && status === "complete") {
          changed = advance(record, "cancelled", now, { outcome: "not handed back" }) || changed;
          record.reported = true;
        }
        continue;
      }
      if (record.status === "needs_input" && status === "complete") { changed = advance(record, "waiting", now, { outcome: "waiting for the user" }) || changed; continue; }
      if (status === "aborted" || why) {
        changed = advance(record, "cancelled", now, { outcome: why ?? "stopped" }) || changed;
        // The user pressed Stop and saw it; a stop the app made itself is reported at the next run.
        record.reported = !why;
      } else {
        changed = advance(record, "failed", now, { outcome: status === "complete" ? "ended without an answer" : "interrupted", problem: status === "complete" ? "The lead's run ended before this finished." : `The lead's run ended (${status}).` }) || changed;
        record.reported = false;
      }
    }
    for (const [callId, batch] of this.calls) if (batch[0]?.runId === runId) this.calls.delete(callId);
    if (changed) await this.touch([conversationId]);
  }

  /** Clocks: time limits on working assignments, the wait on unanswered questions. */
  async tick(): Promise<void> {
    const now = this.host.now();
    const touched: string[] = [];
    for (const record of this.records) {
      if (record.status === "working" && now - (record.startedAt ?? record.createdAt) > this.limits.timeLimitMs) {
        const minutes = Math.round(this.limits.timeLimitMs / 60_000);
        if (advance(record, "failed", now, { outcome: "expired", problem: `${record.assignee.name} ran past the ${minutes} min limit.` })) {
          record.reported = false;
          touched.push(record.conversationId);
          if (!this.stopping.has(record.runId)) {
            this.stopping.set(record.runId, `stopped: ${record.assignee.name} ran past its time limit`);
            void this.host.stop(record.conversationId).catch((error: Error) => this.host.report(error.message));
          }
        }
      }
      const waitingSince = record.events.at(-1)?.at ?? record.createdAt;
      if (record.status === "waiting" && now - waitingSince > this.limits.inputWaitMs) {
        if (advance(record, "failed", now, { outcome: "expired", problem: "The question went unanswered." })) { record.reported = false; touched.push(record.conversationId); }
      }
    }
    if (touched.length) await this.touch(touched);
  }

  /**
   * Instructions for a requester's next run: hand-offs that ended without their outcome reaching it
   * (interrupted by a restart, expired). Offered once; marked reported when that run starts.
   */
  reportsFor(conversationId: string): string | undefined {
    const now = this.host.now();
    const due = this.records.filter((record) => record.conversationId === conversationId && isTerminal(record.status) && !record.reported);
    if (!due.length) { this.offered.delete(conversationId); return undefined; }
    this.offered.set(conversationId, due.map((record) => record.id));
    return ["Hand-offs that ended while you were away (tell the user about each once, and hand a task back only if it still matters):",
      ...due.map((record) => describe(record, now))].join("\n");
  }

  /** The assignment_status tool's text: one assignment, or every open one here and the recent ended ones. */
  status(conversationId: string, id?: string): string {
    const now = this.host.now();
    if (id) {
      const record = this.get(id.trim());
      if (!record || record.conversationId !== conversationId) return `No assignment ${id} in this chat.`;
      return [describe(record, now), ...(record.result ? ["", "Result:", record.result] : [])].join("\n");
    }
    const here = this.forConversation(conversationId);
    const open = here.filter((record) => !isTerminal(record.status));
    const week = now - 7 * 24 * 60 * 60_000;
    const recent = here.filter((record) => isTerminal(record.status) && (record.endedAt ?? 0) >= week).sort((a, b) => (b.endedAt ?? 0) - (a.endedAt ?? 0)).slice(0, 5);
    return [`Open (${open.length}):`, ...(open.length ? open.map((record) => describe(record, now)) : ["none"]),
      "", `Recently ended (${recent.length}, last 7 days):`, ...(recent.length ? recent.map((record) => describe(record, now)) : ["none"])].join("\n");
  }

  /** The user answered a teammate's question from the card: it now waits for the lead to hand it back. */
  async answered(id: string): Promise<Assignment> {
    const record = this.get(id);
    if (!record || (record.status !== "waiting" && record.status !== "needs_input")) throw new Error("This question was already answered or closed.");
    record.events.push({ at: this.host.now(), status: record.status, note: "answered by the user" });
    await this.touch([record.conversationId]);
    return record;
  }
}

/** Why a lead below Full access may not answer its teammate's question itself. */
export function questionGoesToPerson(lead: string, teammate: string, level: ApprovalLevel): string {
  return `${lead} works at the "${level}" approval level, so ${teammate}'s question goes to the person. Do not answer it yourself: end your turn; they answer it on the question card.`;
}

/**
 * What a lead with teammates reads about their questions, by its approval level: at Full access it
 * decides them itself (never sign-ins, payments or secrets); below that it leaves them to the person.
 */
export function teammateQuestionRule(level: ApprovalLevel): string {
  return level === "full"
    ? "Teammate questions: you work at Full access, so when a teammate stops to ask (needs_input), decide it yourself and hand the task back with the answer. Ask the person only for sign-ins, payments or secrets."
    : "Teammate questions: when a teammate stops to ask (needs_input), do not answer it yourself and do not ask with ask_user. End your turn; the person answers it on the question card, and you hand the task back with their answer.";
}

function sectionStatus(value: string, finished: boolean): AssignmentStatus {
  switch (value) {
    case "done": return "done";
    case "needs_input": return "needs_input";
    case "aborted": return "cancelled";
    case "error": case "limit": return "failed";
    default: return finished ? "failed" : "working";
  }
}
