import { expect, it } from "vitest";
import { failureSignature, scanRuns, type RunFacts } from "./health-scan.js";

const run = (runId: string, over: Partial<RunFacts> = {}): RunFacts => ({ runId, conversationId: "c1", chat: { kind: "bot", id: "b1" }, startedAt: 0, endedAt: 1000, status: "complete", credits: 0, failures: {}, ...over });

it("the same failing call three times is one retry loop; a second scan adds nothing; numbers do not change the signature", () => {
  const signature = failureSignature("bash", { command: "exit 3", at: 1700000000 });
  expect(failureSignature("bash", { at: 1, command: "exit 4" })).toBe(signature);
  expect(failureSignature("bash", { command: "ls" })).not.toBe(signature);
  const runs = [run("r1", { failures: { [signature]: { tool: "bash", count: 3 } } })];
  const first = scanRuns(runs, [], 2000);
  expect(first.added).toBe(1);
  expect(first.issues[0]).toMatchObject({ kind: "retry_loop", tool: "bash", count: 3, runId: "r1", chat: { kind: "bot", id: "b1" } });
  expect(scanRuns(runs, first.issues, 3000)).toEqual({ issues: first.issues, added: 0 });
});

it("non-person stops, costly runs and a failure repeated across runs of one chat; runs older than the window are skipped", () => {
  const sig = failureSignature("read", { path: "x" });
  const runs = [
    run("r1", { endedAt: 1000, status: "error", failures: { [sig]: { tool: "read", count: 1 } } }),
    run("r2", { endedAt: 2000, credits: 150, failures: { [sig]: { tool: "read", count: 1 } } }),
    run("r3", { endedAt: 2000, status: "aborted" }),
    run("old", { endedAt: -60 * 60_000, status: "error" }),
  ];
  const { issues } = scanRuns(runs, [], 3000);
  expect(issues.map((issue) => issue.kind).sort()).toEqual(["costly", "repeat_failure", "stopped"]);
  expect(issues.find((issue) => issue.kind === "repeat_failure")).toMatchObject({ runId: "r2", count: 2, tool: "read" });
  expect(JSON.stringify(issues)).not.toContain("\"x\"");
});
