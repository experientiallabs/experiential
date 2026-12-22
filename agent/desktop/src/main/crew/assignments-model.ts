import type { CrewChat } from "../../shared.js";

/**
 * Assignments: one record per hand-off a bot makes with the `subagent` tool (a channel's lead
 * handing a task to a teammate, or a bot running a helper). The rules are pure functions here, so
 * the invariants test (`assignments.test.ts`) can check them without a running app.
 *
 * Lifecycle:
 *   queued       admitted, waiting for the user's first-use approval or for the call to start
 *   working      the teammate is working on it
 *   needs_input  the teammate stopped to ask the user something (inside the lead's run)
 *   waiting      the lead's run ended and the question waits for the user's answer
 *   done | failed | cancelled   terminal: written once, never left
 */
export type AssignmentStatus = "queued" | "working" | "needs_input" | "waiting" | "done" | "failed" | "cancelled";
export const TERMINAL: ReadonlySet<AssignmentStatus> = new Set(["done", "failed", "cancelled"]);
export const isTerminal = (status: AssignmentStatus) => TERMINAL.has(status);

/** Where a status may go next. Terminal states go nowhere. */
const NEXT: Record<AssignmentStatus, readonly AssignmentStatus[]> = {
  queued: ["working", "cancelled", "failed"],
  working: ["needs_input", "done", "failed", "cancelled"],
  needs_input: ["waiting", "done", "failed", "cancelled"],
  waiting: ["done", "failed", "cancelled"],
  done: [], failed: [], cancelled: [],
};

/** One entry of a record's append-only history. Replaying the entries rebuilds the record's status. */
export interface AssignmentEvent { at: number; status: AssignmentStatus; note?: string }

export interface Assignment {
  id: string;
  /** The lead's run every hand-off of one request belongs to. */
  rootId: string;
  /** The assignment this one continues (a task handed back with the user's answer). */
  parentId: string | null;
  /** 1: a teammate of the requester. Teammates cannot hand work on, so nothing is deeper. */
  depth: number;
  /** `person`: the user's own message started the lead's run; `outside`: something else sent it (a trigger, the CLI). */
  origin: "person" | "outside";
  chat: CrewChat;
  conversationId: string;
  runId: string;
  /** The subagent call, once it started, and the task's place in it. */
  callId: string | null;
  index: number;
  requester: { botId: string; name: string };
  /** The teammate (`botId`), or the task's own label for a helper that is not a teammate. */
  assignee: { botId: string | null; name: string; agent: string | null };
  task: string;
  /** The normalized task, for spotting the same work handed out twice. */
  key: string;
  status: AssignmentStatus;
  /** Why it ended or what it waits on: answered, stopped, interrupted, expired, declined, ... */
  outcome?: string;
  result?: string;
  problem?: string;
  question?: string;
  defaultAnswer?: string;
  model?: string;
  createdAt: number;
  startedAt?: number;
  endedAt?: number;
  /** The outcome reached the requester: in its own run, or once at its next run. */
  reported: boolean;
  events: AssignmentEvent[];
}

/** Budgets and clocks. Every value can be overridden; these are the defaults. */
export interface AssignmentLimits {
  /** How long one assignment may work before it fails as expired (and the lead's run is stopped). */
  timeLimitMs: number;
  /** Open (not terminal) assignments one bot or channel may have at once. */
  openPerChat: number;
  /** Hand-offs one lead run may make. */
  perRun: number;
  /** How long a question may wait for the user before the assignment fails as expired. */
  inputWaitMs: number;
  /** How deep hand-offs go: teammates cannot hand work on. */
  maxDepth: number;
}
export const DEFAULT_LIMITS: AssignmentLimits = {
  timeLimitMs: 20 * 60_000,
  openPerChat: 8,
  perRun: 16,
  inputWaitMs: 3 * 24 * 60 * 60_000,
  maxDepth: 1,
};

/** Tasks this short count as the same request only within one chat. */
export const SAME_REQUEST_CHARS = 40;
export const RESULT_CHARS = 4000;

export function normalizeTask(task: string): string {
  return task.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
}

/**
 * Moves a record to `status`, appending to its history. Returns false (and changes nothing) for a
 * move the lifecycle does not allow, so a terminal outcome is written exactly once.
 */
export function advance(record: Assignment, status: AssignmentStatus, now: number, patch: Partial<Pick<Assignment, "outcome" | "result" | "problem" | "question" | "defaultAnswer" | "model">> = {}): boolean {
  if (record.status === status && !isTerminal(status)) {
    Object.assign(record, patch);
    return true;
  }
  if (!NEXT[record.status].includes(status)) return false;
  Object.assign(record, patch);
  if (patch.result !== undefined) record.result = clip(patch.result);
  record.status = status;
  if (status === "working") record.startedAt ??= now;
  if (isTerminal(status)) record.endedAt = now;
  record.events.push({ at: now, status, ...(patch.outcome ? { note: patch.outcome } : {}) });
  return true;
}

/** The status a record's history leads to. */
export function replay(events: readonly AssignmentEvent[]): AssignmentStatus {
  let status: AssignmentStatus = "queued";
  for (const event of events) if (status === event.status || NEXT[status].includes(event.status)) status = event.status;
  return status;
}

export function clip(text: string, limit = RESULT_CHARS): string {
  return text.length <= limit ? text : `${text.slice(0, limit)}\n[${text.length - limit} more characters]`;
}

/** One task of a subagent call, as the lead wrote it. */
/** `answer`: the lead's own answer to the question this teammate asked it (the task is handed back with it). */
export interface HandOffTask { task: string; agent: string | null; name: string | null; answer: string | null }

/** Reads a subagent call's arguments; tasks that are not objects with a task text are left out. */
export function handOffTasks(args: Record<string, unknown>): HandOffTask[] {
  if (!Array.isArray(args.tasks)) return [];
  return args.tasks.flatMap((entry): HandOffTask[] => {
    if (!entry || typeof entry !== "object") return [];
    const { task, agent, name, answer } = entry as Record<string, unknown>;
    if (typeof task !== "string") return [];
    const text = (value: unknown) => typeof value === "string" && value.trim() ? value.trim() : null;
    return [{ task, agent: text(agent), name: text(name), answer: text(answer) }];
  });
}

/** Whether a call's tasks are the ones recorded for it (in order), to tie a started call to its admission. */
export function sameTasks(records: readonly Assignment[], tasks: readonly HandOffTask[]): boolean {
  return records.length === tasks.length && records.every((record, index) => record.task === tasks[index]!.task && record.assignee.agent === tasks[index]!.agent);
}

export type Admission = { ok: true } | { ok: false; reason: string };

/** A hand-off about to be admitted, with who asks and to whom each task goes. */
export interface HandOffRequest {
  chat: CrewChat;
  conversationId: string;
  runId: string;
  requester: { botId: string; name: string };
  /** The requester's depth: 0 for a bot the user (or a trigger) talks to. */
  depth: number;
  /** `answer`: the lead hands a teammate's task back with its own answer to the teammate's question. */
  tasks: { task: string; assignee: Assignment["assignee"]; answer?: string | null }[];
  /** Agent names the requester may hand work to (its teammates), when it is in a channel. */
  teammates: readonly string[] | null;
}

/**
 * The enqueue checks. Never throws: every refusal is a typed reason the lead reads.
 * - the requester's run is the one asking (checked by the caller) and within the depth limit;
 * - no work back to the requester itself, and only to its teammates in a channel;
 * - the same task is not handed to the same teammate while an earlier one is open (in this chat,
 *   or, for a request of 40 characters or more, in any chat);
 * - the run's and the chat's budgets hold.
 */
export function admit(request: HandOffRequest, open: readonly Assignment[], runCount: number, limits: AssignmentLimits = DEFAULT_LIMITS): Admission {
  try {
    if (!request.tasks.length) return { ok: true };
    if (request.depth + 1 > limits.maxDepth) return { ok: false, reason: "Teammates cannot hand work on. Do the task yourself." };
    const seen = new Set<string>();
    for (const { task, assignee, answer } of request.tasks) {
      if (assignee.botId && assignee.botId === request.requester.botId) return { ok: false, reason: `${request.requester.name} cannot hand work to itself. Do it yourself or hand it to a teammate.` };
      if (request.teammates && assignee.agent && !request.teammates.includes(assignee.agent.toLowerCase())) {
        return { ok: false, reason: `"${assignee.agent}" is not a teammate here. Teammates: ${request.teammates.join(", ") || "none"}.` };
      }
      const key = normalizeTask(task);
      const who = assignee.botId ?? `label:${assignee.name.toLowerCase()}`;
      if (seen.has(`${who}\n${key}`)) return { ok: false, reason: `The same task is handed to ${assignee.name} twice in this call. Send it once.` };
      seen.add(`${who}\n${key}`);
      // A question waiting in this chat (or one the lead answers itself in this run) is continued by handing the task back, not duplicated.
      const twin = open.find((record) => !isTerminal(record.status) && record.key === key
        && !(record.status === "waiting" && record.conversationId === request.conversationId)
        && !(record.status === "needs_input" && answer && record.conversationId === request.conversationId && record.runId === request.runId)
        && (record.assignee.botId ?? `label:${record.assignee.name.toLowerCase()}`) === who
        && (record.conversationId === request.conversationId || key.length >= SAME_REQUEST_CHARS));
      if (twin) {
        const where = twin.conversationId === request.conversationId ? "" : " for another chat";
        return { ok: false, reason: `${assignee.name} is already on this task${where} (assignment ${twin.id}, ${twin.status}). Wait for it; check it with assignment_status.` };
      }
    }
    if (runCount + request.tasks.length > limits.perRun) {
      return { ok: false, reason: `This request already made ${runCount} hand-offs; the limit is ${limits.perRun}. Finish with what you have.` };
    }
    const openHere = open.filter((record) => record.conversationId === request.conversationId && !isTerminal(record.status)).length;
    if (openHere + request.tasks.length > limits.openPerChat) {
      return { ok: false, reason: `${openHere} hand-offs are still open here; at most ${limits.openPerChat} may be open at once. Wait for some to finish.` };
    }
    return { ok: true };
  } catch (error) {
    return { ok: false, reason: `The hand-off could not be checked (${(error as Error).message}).` };
  }
}

/** One line per assignment, for the assignment_status tool. */
export function describe(record: Assignment, now: number): string {
  const age = (from: number) => {
    const minutes = Math.max(0, Math.round((now - from) / 60_000));
    return minutes < 60 ? `${minutes} min` : `${Math.round(minutes / 60)} h`;
  };
  const when = isTerminal(record.status) ? `ended ${age(record.endedAt ?? record.createdAt)} ago` : `for ${age(record.startedAt ?? record.createdAt)}`;
  const head = `${record.id} | ${record.assignee.name} | ${record.status}${record.outcome ? ` (${record.outcome})` : ""} | ${when}`;
  const lines = [head, `  task: ${clip(record.task.replace(/\s+/g, " "), 200)}`];
  if (record.question) lines.push(`  question: ${record.question}${record.defaultAnswer ? ` (default: ${record.defaultAnswer})` : ""}`);
  if (record.problem) lines.push(`  problem: ${record.problem}`);
  return lines.join("\n");
}
