/**
 * Cron runs in process against the local fake gateway: a due cron runs once with its missed times
 * logged, the unattended guard declines tools that need approval unless allowed, the budget and
 * turn limit stop a run, and two ticks at once run a cron once.
 */

import { existsSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { resolveGateway } from "../gateway/config.js";
import { type FakeGateway, startFakeGateway } from "../testing/fake-gateway.js";
import { executeCronCommand } from "./command.js";
import { cronTick, type CronRunDeps, runLocked } from "./runner.js";
import { createCronSession } from "./session.js";
import { type CronJob, CronStore } from "./store.js";

let gateway: FakeGateway;
let root: string;
let home: string;
let project: string;
let store: CronStore;

beforeAll(async () => {
  gateway = await startFakeGateway();
  root = mkdtempSync(join(tmpdir(), "exp-code-cron-run-"));
});
afterAll(async () => {
  await gateway.close();
  rmSync(root, { recursive: true, force: true });
});
beforeEach(() => {
  home = mkdtempSync(join(root, "home-"));
  project = join(home, "project");
  mkdirSync(project);
  store = new CronStore({ dir: join(home, "crons") });
  gateway.script([]);
});

function deps(): CronRunDeps {
  const env = { EXP_GATEWAY_KEY: "k", EXP_CODE_BASE_URL: gateway.baseUrl, HOME: home };
  const gatewayConfig = resolveGateway(env).config!;
  return { store, createSession: (job, sessionDir) => createCronSession(job, sessionDir, { home, env, gateway: gatewayConfig }) };
}

function add(overrides: Partial<Omit<CronJob, "id">> = {}): CronJob {
  const job = store.add({ schedule: "0 9 * * *", timeZone: "UTC", prompt: "Summarize the folder", cwd: project, allowTools: [], budgetUsd: 1, maxTurns: 10, ...overrides });
  // Created two days ago, so two 09:00s have passed (or one, before 09:00 today).
  store.save({ ...job, createdAt: Date.now() - 2 * 86_400_000 - 60_000 });
  return store.get(job.id)!;
}

/** The tool results the model was sent, in order. */
function toolResults(): string[] {
  return gateway.completions().flatMap((body) =>
    ((body.messages as { role: string; content: unknown }[] | undefined) ?? [])
      .filter((message) => message.role === "tool")
      .map((message) => (typeof message.content === "string" ? message.content : JSON.stringify(message.content)))
  );
}

describe("cron runs", () => {
  it("runs a due cron once, logs the times it missed, and keeps the transcript", async () => {
    const job = add();
    gateway.script([{ text: "Here is the summary." }]);
    const [outcome] = await cronTick(deps());
    expect(outcome).toMatchObject({ kind: "ran", record: { status: "done", trigger: "schedule", turns: 1, summary: "Here is the summary." } });
    const record = outcome!.kind === "ran" ? outcome!.record : undefined;
    expect(record!.costUsd).toBeCloseTo(0.001, 6);
    expect(existsSync(record!.sessionFile!)).toBe(true);
    const logs = store.logs(job.id);
    expect(logs.map((entry) => entry.kind)).toEqual(["missed", "run"]);
    expect(logs[0]).toMatchObject({ kind: "missed", count: 1 });
    expect(store.state(job.id).lastSlot).toBe(record!.slot);
    // Nothing is due any more: the next tick runs nothing.
    const before = gateway.completions().length;
    expect((await cronTick(deps()))[0]).toMatchObject({ kind: "idle" });
    expect(gateway.completions().length).toBe(before);
    // The unattended system prompt went with the request.
    expect(JSON.stringify(gateway.completions().at(-1))).toContain("This is a scheduled run of a cron");
  }, 30_000);

  it("declines a tool that needs approval unless the cron allows it", async () => {
    const job = add();
    gateway.script([{ calls: [{ name: "bash", arguments: { command: "touch made.txt" } }] }, { text: "could not" }]);
    await runLocked(job, Date.now(), "manual", deps());
    expect(existsSync(join(project, "made.txt"))).toBe(false);
    expect(toolResults().join("\n")).toContain("bash was declined");

    const allowed = add({ allowTools: ["bash"] });
    gateway.script([{ calls: [{ name: "bash", arguments: { command: "touch made.txt" } }] }, { text: "made it" }]);
    const outcome = await runLocked(allowed, Date.now(), "manual", deps());
    expect(outcome).toMatchObject({ kind: "ran", record: { status: "done" } });
    expect(existsSync(join(project, "made.txt"))).toBe(true);
  }, 30_000);

  it("declines ask_user (nobody is there) but lets read-only tools run", async () => {
    const job = add();
    gateway.script([{ calls: [{ name: "ask_user", arguments: { question: "Which?", options: ["a", "b"] } }, { name: "ls", arguments: { path: "." } }] }, { text: "ok" }]);
    await runLocked(job, Date.now(), "manual", deps());
    const results = toolResults().join("\n");
    expect(results).toContain("ask_user was declined");
    expect(results).not.toContain("ls was declined");
  }, 30_000);

  it("stops a run at its credit budget and at its turn limit", async () => {
    const call = { calls: [{ name: "ls", arguments: { path: "." } }] };
    const budget = add({ budgetUsd: 0.0015 });
    gateway.script([call, call, call, call]);
    const before = gateway.completions().length;
    const spent = await runLocked(budget, Date.now(), "manual", deps());
    expect(spent).toMatchObject({ kind: "ran", record: { status: "budget", turns: 2 } });
    expect(gateway.completions().length - before).toBe(2);

    const turns = add({ maxTurns: 3 });
    gateway.script([call, call, call, call, call]);
    const limited = await runLocked(turns, Date.now(), "manual", deps());
    expect(limited).toMatchObject({ kind: "ran", record: { status: "turns", turns: 3 } });
    expect(store.logs(turns.id).at(-1)).toMatchObject({ kind: "run", status: "turns" });
  }, 30_000);

  it("runs a cron once when two ticks run at the same time", async () => {
    add();
    gateway.script([{ text: "slow one", delayMs: 600 }, { text: "should not run" }]);
    const before = gateway.completions().length;
    const [first, second] = await Promise.all([cronTick(deps()), cronTick(deps())]);
    const outcomes = [...first!, ...second!];
    expect(outcomes.filter((outcome) => outcome.kind === "ran")).toHaveLength(1);
    expect(outcomes.filter((outcome) => outcome.kind !== "ran")).toHaveLength(1);
    expect(gateway.completions().length - before).toBe(1);
  }, 30_000);

  it("runs a cron by hand through the command table without touching its schedule", async () => {
    const job = add();
    gateway.script([{ text: "manual answer" }]);
    const lines: string[] = [];
    const code = await executeCronCommand(["run", job.id], { store, cwd: project, out: (line) => lines.push(line), runDeps: async () => deps() });
    expect(code).toBe(0);
    expect(lines.join("\n")).toContain("manual run done");
    expect(lines.join("\n")).toContain("transcript: exp-code --session ");
    expect(store.state(job.id).lastSlot).toBeUndefined();
  }, 30_000);
});
