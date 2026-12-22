/**
 * Invariants of Crew assignments (hand-offs made with the subagent tool):
 *   I1  No orphan work: when the lead's run ends, none of its assignments stays queued or working.
 *   I2  One outcome: a terminal status is written once and never changes.
 *   I3  One report: an outcome that missed its requester is offered once and marked reported once.
 *   I4  Stop cascades: stopping the lead cancels every open assignment of that run.
 *   I5  No overlap: the same task is not handed to the same teammate while an earlier one is open.
 *   I6  Restart never re-runs: open work fails as interrupted (questions keep waiting).
 *   I7  The history rebuilds the row: replaying a record's events gives its status.
 *   I8  Budgets and clocks hold: per-run and per-chat caps refuse, time limits expire and stop.
 *   I9  Wake only at the requester's next run: the book never starts a run itself.
 *   I10 Admission never throws: every refusal is a reason the lead reads.
 */
import { describe, expect, it } from "vitest";
import type { RunEvent } from "../../../../src/runner/protocol.js";
import { admit, advance, DEFAULT_LIMITS, replay, type Assignment } from "./assignments-model.js";
import { AssignmentBook, questionGoesToPerson, teammateQuestionRule, type BookHost, type HandOffRun } from "./assignments.js";

function harness(limits: BookHost["limits"] = {}) {
  let saved: unknown = null;
  let clock = 1_000_000;
  let counter = 0;
  const stopped: string[] = [];
  const host: BookHost = {
    read: async () => saved, write: async (value) => { saved = value; }, stop: async (id) => { stopped.push(id); },
    changed: () => {}, report: (problem) => { throw new Error(problem); }, now: () => clock, id: () => `${++counter}`, limits,
  };
  const book = new AssignmentBook(host);
  return { book, host, stopped, advanceClock: (ms: number) => { clock += ms; }, saved: () => saved };
}

const run = (runId = "run-1", conversationId = "conv-1"): HandOffRun => ({
  chat: { kind: "channel", id: "chan" }, conversationId, runId,
  requester: { botId: "lead", name: "Nova" },
  teammates: [{ botId: "orin", name: "Orin", agent: "orin" }, { botId: "ada", name: "Ada", agent: "ada" }],
});
const call = (...tasks: [string, string][]) => ({ tasks: tasks.map(([agent, task]) => ({ agent, task })) });
let seq = 0;
const event = (body: Record<string, unknown>): RunEvent => ({ seq: ++seq, ts: 0, ...body }) as RunEvent;
const section = (index: number, label: string, status: string, body = "", extra = "") => `## Subagent ${index}: ${label} (experiential-small, ${status})\nUsage: 1 model call${extra ? `\n${extra}` : ""}\n\n${body}`;

async function started(book: AssignmentBook, args: Record<string, unknown> = call(["orin", "Research the market"]), id = "call-1", r = run()) {
  expect(await book.review(r, "subagent", args)).toEqual({ ok: true });
  await book.events(r, r.conversationId, r.runId, [event({ type: "tool_start", id, name: "subagent", args })]);
  return book.forConversation(r.conversationId).filter((record) => record.callId === id);
}

describe("assignments", () => {
  it("records a hand-off from queued through working to done, reported in the lead's own run", async () => {
    const { book } = harness();
    const args = call(["orin", "Research the market"]);
    await book.review(run(), "subagent", args);
    expect(book.all()[0]).toMatchObject({ status: "queued", assignee: { botId: "orin", name: "Orin" }, requester: { botId: "lead" }, depth: 1, rootId: "run-1" });
    await book.events(run(), "conv-1", "run-1", [event({ type: "tool_start", id: "c", name: "subagent", args })]);
    expect(book.all()[0]!.status).toBe("working");
    await book.events(run(), "conv-1", "run-1", [event({ type: "tool_end", id: "c", name: "subagent", isError: false, output: `${section(1, "orin", "done", "Growing fast.")}\n\nTotal subagent cost: $0.01`, durationMs: 5 })]);
    expect(book.all()[0]).toMatchObject({ status: "done", result: "Growing fast.", reported: true, model: "experiential-small" });
    expect(book.status("conv-1")).toContain("Recently ended (1");
    expect(book.status("conv-1", book.all()[0]!.id)).toContain("Growing fast.");
  });

  it("I1/I4: Stop cancels every open assignment of the run, and a failed run fails them", async () => {
    const { book } = harness();
    await started(book, call(["orin", "Task A"], ["ada", "Task B"]));
    await book.review(run(), "subagent", call(["orin", "Task C"]));
    await book.runEnded("conv-1", "run-1", "aborted");
    expect(book.all().map((record) => [record.status, record.outcome, record.reported])).toEqual([
      ["cancelled", "stopped", true], ["cancelled", "stopped", true], ["cancelled", "stopped", true]]);
    const other = harness();
    await started(other.book, call(["orin", "Task A"]), "c", run("run-2"));
    await other.book.runEnded("conv-1", "run-2", "error");
    expect(other.book.all()[0]).toMatchObject({ status: "failed", outcome: "interrupted", reported: false });
  });

  it("I2: a terminal outcome is written once", async () => {
    const { book } = harness();
    const [record] = await started(book);
    await book.runEnded("conv-1", "run-1", "aborted");
    const history = record!.events.length;
    expect(advance(record!, "done", 1)).toBe(false);
    await book.events(run(), "conv-1", "run-1", [event({ type: "tool_end", id: "call-1", name: "subagent", isError: false, output: section(1, "orin", "done", "late"), durationMs: 1 })]);
    expect(record).toMatchObject({ status: "cancelled", events: { length: history } });
  });

  it("I3/I9: an outcome that missed its requester is offered to its next run once, never by starting a run", async () => {
    const { book, stopped } = harness();
    await started(book);
    await book.runEnded("conv-1", "run-1", "interrupted");
    const text = book.reportsFor("conv-1");
    expect(text).toContain("Orin | failed (interrupted)");
    expect(stopped).toEqual([]);
    await book.runStarted("conv-1");
    expect(book.all()[0]!.reported).toBe(true);
    expect(book.reportsFor("conv-1")).toBeUndefined();
    await book.runStarted("conv-1");
    expect(book.all()[0]!.events.filter((entry) => entry.note === "reported")).toHaveLength(1);
  });

  it("I5: refuses the same task to the same teammate while it is open, here or (for a long request) in another chat", async () => {
    const { book } = harness();
    await started(book, call(["orin", "Research the market for our launch next month"]));
    const again = await book.review(run("run-1"), "subagent", call(["orin", "research the market, for our launch next month!"]));
    expect(again).toMatchObject({ ok: false, reason: expect.stringContaining("Orin is already on this task") });
    const elsewhere = await book.review(run("run-9", "conv-2"), "subagent", call(["orin", "Research the market for our launch next month"]));
    expect(elsewhere).toMatchObject({ ok: false, reason: expect.stringContaining("for another chat") });
    expect(await book.review(run("run-9", "conv-2"), "subagent", call(["orin", "Short task"]))).toEqual({ ok: true });
    expect(await book.review(run(), "subagent", call(["ada", "Research the market for our launch next month"]))).toEqual({ ok: true });
    // The same task twice for one teammate in one call is one hand-off: the runner runs it once.
    const before = book.all().length;
    expect(await book.review(run("run-2"), "subagent", call(["ada", "Same"], ["ada", "same!"]))).toEqual({ ok: true });
    expect(book.all().slice(before).map((record) => record.task)).toEqual(["Same"]);
    expect(await book.review(run(), "subagent", call(["nova", "x"]))).toMatchObject({ ok: false, reason: expect.stringContaining("not a teammate") });
  });

  it("a teammate's question waits for the user, and handing the task back continues it", async () => {
    const { book } = harness();
    await started(book, call(["orin", "Name the launch"]));
    await book.events(run(), "conv-1", "run-1", [event({ type: "tool_end", id: "call-1", name: "subagent", isError: false,
      output: section(1, "orin", "needs_input", "I drafted two names.\nNEEDS INPUT: Which name?\nDefault: Comet", "Question: Which name?\nDefault: Comet"), durationMs: 1 })]);
    expect(book.all()[0]).toMatchObject({ status: "needs_input", question: "Which name?", defaultAnswer: "Comet" });
    await book.runEnded("conv-1", "run-1", "complete");
    expect(book.all()[0]!.status).toBe("waiting");
    await book.answered(book.all()[0]!.id);
    await started(book, call(["orin", "Name the launch: use Comet"]), "call-2", run("run-2"));
    const [first, second] = book.all();
    expect(first).toMatchObject({ status: "done", outcome: expect.stringContaining(`continued as ${second!.id}`) });
    expect(second).toMatchObject({ parentId: first!.id, status: "working" });
  });

  it("a lead that answers a teammate's question itself, in the same run, continues it and leaves nothing waiting for the user", async () => {
    const { book } = harness();
    await started(book, call(["orin", "Name the launch"]));
    await book.events(run(), "conv-1", "run-1", [event({ type: "tool_end", id: "call-1", name: "subagent", isError: false,
      output: section(1, "orin", "needs_input", "Two names.\nNEEDS INPUT: Which name?\nDefault: Comet", "Question: Which name?\nDefault: Comet"), durationMs: 1 })]);
    // The same task restated with the lead's answer is a continuation, not a second copy of the open task.
    await started(book, { tasks: [{ agent: "orin", task: "Name the launch", answer: "Comet" }] }, "call-2");
    const [first, second] = book.all();
    expect(first).toMatchObject({ status: "done", outcome: `answered by Nova; continued as ${second!.id}` });
    expect(second).toMatchObject({ parentId: first!.id, status: "working" });
    await book.runEnded("conv-1", "run-1", "complete");
    expect(book.all().some((record) => record.status === "waiting")).toBe(false);
  });

  it("a lead below Full access may not answer its teammate's question: the hand-back is refused and the question waits for the person", async () => {
    const { book } = harness();
    const asking: HandOffRun = { ...run(), requesterLevel: "ask" };
    await started(book, call(["orin", "Name the launch"]), "call-1", asking);
    await book.events(asking, "conv-1", "run-1", [event({ type: "tool_end", id: "call-1", name: "subagent", isError: false,
      output: section(1, "orin", "needs_input", "Two names.\nNEEDS INPUT: Which name?\nDefault: Comet", "Question: Which name?\nDefault: Comet"), durationMs: 1 })]);
    const verdict = await book.review(asking, "subagent", { tasks: [{ agent: "orin", task: "Name the launch", answer: "Comet" }] });
    expect(verdict).toEqual({ ok: false, reason: questionGoesToPerson("Nova", "Orin", "ask") });
    await book.runEnded("conv-1", "run-1", "complete");
    expect(book.all().map((record) => record.status)).toEqual(["waiting"]);
    // Handing a task to the teammate without an answer is still a plain hand-off.
    expect(await book.review({ ...asking, runId: "run-2" }, "subagent", call(["ada", "Check the numbers"]))).toEqual({ ok: true });
  });

  it("tells a lead how to treat teammate questions by its level", () => {
    expect(teammateQuestionRule("full")).toContain("decide it yourself");
    for (const level of ["ask", "edits", "auto"] as const) expect(teammateQuestionRule(level)).toContain("the person answers it on the question card");
  });

  it("a call whose start is read before its review is admitted once, not refused as its own twin", async () => {
    const { book } = harness();
    const args = call(["orin", "Name the launch"]);
    await book.events(run(), "conv-1", "run-1", [event({ type: "tool_start", id: "call-1", name: "subagent", args })]);
    expect(await book.review(run(), "subagent", args)).toEqual({ ok: true });
    expect(book.all()).toHaveLength(1);
    expect(book.all()[0]).toMatchObject({ status: "working", callId: "call-1" });
    // A second identical call in the same run is still refused.
    expect(await book.review(run(), "subagent", args)).toMatchObject({ ok: false });
  });

  it("I6: on restart nothing re-runs: working fails as interrupted, a waiting question keeps waiting", async () => {
    const first = harness();
    await started(first.book, call(["orin", "Task A"]));
    await first.book.review(run(), "subagent", call(["ada", "Task B"]));
    await started(first.book, call(["ada", "Task C"]), "call-3");
    await first.book.events(run(), "conv-1", "run-1", [event({ type: "tool_end", id: "call-3", name: "subagent", isError: false, output: section(1, "ada", "needs_input", "", "Question: Which?"), durationMs: 1 })]);
    await first.book.events(run(), "conv-1", "run-1", [event({ type: "tool_update", id: "call-1", output: section(1, "orin", "running") })]);
    const saved = first.saved();
    const second = harness();
    second.host.read = async () => saved;
    await second.book.load();
    expect(second.book.all().map((record) => [record.task, record.status, record.outcome])).toEqual([
      ["Task A", "failed", "interrupted"], ["Task B", "failed", "interrupted"], ["Task C", "waiting", "asked the user"]]);
    expect(second.book.reportsFor("conv-1")).toContain("Task A");
  });

  it("I7: replaying a record's history rebuilds its status, and a drifted row is repaired on load", async () => {
    const { book, saved } = harness();
    const [record] = await started(book);
    expect(replay(record!.events)).toBe(record!.status);
    await book.runEnded("conv-1", "run-1", "aborted");
    expect(replay(record!.events)).toBe("cancelled");
    const file = saved() as { records: Assignment[] };
    file.records[0]!.status = "working";
    const next = harness();
    next.host.read = async () => file;
    await next.book.load();
    expect(next.book.all()[0]!.status).toBe("cancelled");
  });

  it("I8: per-run and per-chat budgets refuse, a time limit expires the assignment and stops the lead once", async () => {
    const { book, stopped, advanceClock } = harness({ perRun: 3, openPerChat: 2, timeLimitMs: 60_000 });
    expect(await book.review(run(), "subagent", call(["orin", "a"], ["ada", "b"], ["orin", "c"]))).toMatchObject({ ok: false, reason: expect.stringContaining("at most 2 may be open") });
    await started(book, call(["orin", "a"], ["ada", "b"]));
    expect(await book.review(run(), "subagent", call(["orin", "c"], ["ada", "d"]))).toMatchObject({ ok: false, reason: expect.stringContaining("limit is 3") });
    advanceClock(61_000);
    await book.tick();
    await book.tick();
    expect(stopped).toEqual(["conv-1"]);
    expect(book.all().map((record) => [record.status, record.outcome])).toEqual([["failed", "expired"], ["failed", "expired"]]);
    await book.runEnded("conv-1", "run-1", "aborted");
    expect(book.reportsFor("conv-1")).toContain("ran past the 1 min limit");
  });

  it("I8: a question nobody answers expires after the input wait", async () => {
    const { book, advanceClock } = harness({ inputWaitMs: 1000 });
    const [record] = await started(book);
    advance(record!, "needs_input", 1_000_000); advance(record!, "waiting", 1_000_000);
    advanceClock(2000);
    await book.tick();
    expect(record).toMatchObject({ status: "failed", outcome: "expired", reported: false });
  });

  it("I10: admission returns reasons and never throws, even on malformed input", () => {
    const broken = { chat: { kind: "bot", id: "b" }, conversationId: "c", runId: "r", requester: { botId: "b", name: "B" }, depth: 0,
      tasks: [{ task: "x", assignee: { botId: null, name: "x", agent: "x" } }] };
    Object.defineProperty(broken, "teammates", { get: () => { throw new Error("boom"); } });
    expect(admit(broken as never, [], 0, DEFAULT_LIMITS)).toMatchObject({ ok: false, reason: expect.stringContaining("could not be checked") });
    expect(admit({ chat: { kind: "bot", id: "b" }, conversationId: "c", runId: "r", requester: { botId: "b", name: "B" }, depth: 1, tasks: [{ task: "x", assignee: { botId: null, name: "x", agent: null } }], teammates: null }, [], 0))
      .toMatchObject({ ok: false, reason: expect.stringContaining("cannot hand work on") });
  });

  it("a declined call cancels its assignments; a helper without a teammate is recorded by its label", async () => {
    const { book } = harness();
    const args = { tasks: [{ task: "Summarize", name: "summary" }] };
    await started(book, args);
    expect(book.all()[0]!.assignee).toEqual({ botId: null, name: "summary", agent: null });
    await book.events(run(), "conv-1", "run-1", [event({ type: "tool_end", id: "call-1", name: "subagent", isError: true, output: "The user declined this tool request.", durationMs: 1 })]);
    expect(book.all()[0]).toMatchObject({ status: "cancelled", outcome: "declined" });
  });
});
