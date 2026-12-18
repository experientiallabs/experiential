import { describe, expect, it } from "vitest";
import { checkWorkflow } from "./format.js";
import { ruleHolds, WorkflowRunner } from "./runner.js";
import { WorkflowStore } from "./store.js";
import { memoryFiles } from "./testing.js";
import { RUN_HEADER, type RunRecord } from "./types.js";

function setup(steps: unknown[], inputs: unknown[] = []) {
  let now = 1_000_000;
  const store = new WorkflowStore(memoryFiles(), () => now);
  const seen: RunRecord[] = [];
  const runner = new WorkflowRunner({ store, now: () => now, changed: (run) => seen.push(structuredClone(run)) });
  const ready = store.save(checkWorkflow({ version: 1, name: "triage", summary: "Triage", inputs, steps }), true);
  return { store, runner, seen, ready, tick: (ms: number) => { now += ms; } };
}
const call = { conversationId: "c1", botId: "b1" };
const tokenOf = (text: string) => RUN_HEADER.exec(text)![1]!;

describe("workflow runner", () => {
  it("hands steps with inputs, stops at a decision, follows the chosen case", async () => {
    const { runner, store, ready } = setup([
      { id: "s1", label: "Count", kind: "shell", command: "wc -l \"$file\"" },
      { id: "s2", label: "Big?", kind: "decide", question: "Is it big?", cases: [{ name: "big", rules: [{ step: "s1", op: "gt", value: 100 }] }, { name: "small" }] },
      { id: "s3", label: "Split", kind: "ai", instruction: "Split it", when: { decide: "s2", case: "big" } },
      { id: "s4", label: "Note", kind: "file", path: "note.md", content: { $step: "s1" }, when: { decide: "s2", case: "small" } },
    ], [{ name: "file", default: "a.txt" }]);
    await ready;
    const first = await runner.start("/triage".replace("/", ""), {}, call);
    expect(first).toContain("export file='a.txt'; wc -l \"$file\"");
    expect(first).not.toContain("[s2]");
    const token = tokenOf(first);
    expect((await store.run(token))!.savedInputs).toEqual(["file"]);
    const second = await runner.resume(token, '{"steps":[{"id":"s1","ok":true,"output":"12"}]}');
    expect(second).toContain("Choose exactly one case");
    const third = await runner.resume(token, "small");
    expect(third).toContain("[s4]");
    expect(third).toContain("Write this to note.md");
    expect(third.split("\n")).toContain("12");
    const done = await runner.resume(token, '{"steps":[{"id":"s4","ok":true}]}');
    expect(done).toContain("finished");
    const run = (await store.run(token))!;
    expect(run.status).toBe("finished");
    expect(run.steps.map((step) => step.state)).toEqual(["done", "done", "not-taken", "done"]);
  });
  it("decides by rules when it can and flags a case nobody saved", async () => {
    const { runner, store, ready } = setup([
      { id: "s1", label: "Check", kind: "shell", command: "curl -s https://x" },
      { id: "s2", label: "Kind", kind: "decide", question: "Which?", cases: [{ name: "ok", rules: [{ step: "s1", path: "status", op: "eq", value: "ok" }] }, { name: "other", rules: [{ step: "s1", op: "exists" }] }] },
    ]);
    await ready;
    const token = tokenOf(await runner.start("triage", undefined, call));
    expect(await runner.resume(token, '{"steps":[{"id":"s1","ok":true,"output":"{\\"status\\":\\"ok\\"}"}]}')).toContain("finished");
    expect((await store.run(token))!).toMatchObject({ chosen: { s2: "ok" }, unsavedCase: { decide: "s2", case: "ok" } });
  });
  it("stops at a failed step or check, resumes, and remembers the fix", async () => {
    const { runner, store, ready } = setup([
      { id: "s1", label: "Build", kind: "shell", command: "make", check: { rule: { step: "s1", op: "contains", value: "built" } } },
      { id: "s2", label: "Ship", kind: "shell", command: "make ship" },
    ]);
    await ready;
    const token = tokenOf(await runner.start("triage", {}, call));
    expect(await runner.resume(token, '{"steps":[{"id":"s1","ok":true,"output":"nope"}]}')).toContain("stopped at s1");
    expect((await store.run(token))!).toMatchObject({ status: "stopped", stoppedAt: "s1", steps: [{ state: "failed", error: expect.stringContaining("Check failed") }, { state: "waiting" }] });
    const next = await runner.resume(token, '{"steps":[{"id":"s1","ok":true,"output":"built","fix":{"command":"make all"}}]}');
    expect(next).toContain("[s2]");
    expect((await store.run(token))!.recovered).toEqual({ step: "s1", fix: { command: "make all" } });
  });
  it("asks for missing inputs and refuses unknown ones", async () => {
    const { runner, ready } = setup([{ id: "s1", label: "x", kind: "browser", url: { $arg: "site" } }], [{ name: "site", description: "the page" }]);
    await ready;
    await expect(runner.start("triage", {}, call)).rejects.toThrow("Ask the user for: site (the page)");
    await expect(runner.start("triage", { nope: "1" }, call)).rejects.toThrow(/no input nope/);
    await expect(runner.start("nothing", {}, call)).rejects.toThrow(/Saved: triage/);
  });
  it("enforces the run limit but not while stopped", async () => {
    const { runner, ready, tick } = setup([{ id: "s1", label: "x", kind: "shell", command: "a" }, { id: "s2", label: "y", kind: "shell", command: "b" }]);
    await ready;
    const token = tokenOf(await runner.start("triage", {}, call));
    await runner.resume(token, '{"steps":[{"id":"s1","ok":false,"error":"boom"}]}');
    tick(60 * 60_000);
    expect(await runner.resume(token, '{"steps":[{"id":"s1","ok":true}]}')).toContain("[s2]");
    tick(16 * 60_000);
    expect(await runner.resume(token, '{"steps":[{"id":"s2","ok":true}]}')).toContain("15-minute limit");
    await expect(runner.resume(token, "x")).rejects.toThrow(/expired/);
  });
  it("evaluates rules", () => {
    const outputs = new Map([["s1", '{"n": 5, "items": ["a"]}']]);
    expect(ruleHolds({ step: "s1", path: "n", op: "lt", value: 6 }, outputs)).toBe(true);
    expect(ruleHolds({ step: "s1", path: "items.0", op: "eq", value: "a" }, outputs)).toBe(true);
    expect(ruleHolds({ step: "s1", path: "missing", op: "exists" }, outputs)).toBe(false);
    expect(ruleHolds({ step: "s2", op: "exists" }, outputs)).toBeUndefined();
  });
});
