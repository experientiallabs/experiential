import { describe, expect, it } from "vitest";
import type { CloudAgent, CloudTurn } from "../../../cloud-types.js";
import type { Turn } from "../../../shared.js";
import { formFor } from "../automations/schedule-form.js";
import { cloudProblem, cloudState, KEEP_ON_SETTLE_MS, noteKeptOn, formOfSchedule, lastRunLine, scheduleBody, scheduleSummary, steerDelivered, turnOf, workspacePath } from "./model.js";
import { mergeEvents } from "./store.js";
import { turnFileChanges } from "../chat/cards/turn-files.js";

const agent = (change: Partial<CloudAgent> = {}): CloudAgent => ({
  agentId: "a1", sessionId: "s1", ownerUserId: "u1", name: "Digest", model: "claude-fable-5.1", desired: "running", process: null, container: "stopped",
  hostOnline: true, keepOn: false, activeRunId: null, lastError: null, stoppedForCredits: false, outOfCredits: false, workspaceRoot: "/srv/cloud-agents/a1/work", schedule: null, createdAt: "2026-12-20T10:00:00Z", updatedAt: "2026-12-20T10:00:00Z", ...change,
});
const base = formFor(undefined, "Europe/Amsterdam", Date.UTC(2026, 11, 24, 9));

describe("cloud sessions model", () => {
  // One assertion per row of the platform's precedence table.
  it.each([
    ["out of credits (reported while running)", { outOfCredits: true, container: "running", keepOn: true }, "noCredits"],
    ["out of credits (stopped for credits)", { stoppedForCredits: true, desired: "stopped" }, "noCredits"],
    ["turned off", { desired: "stopped", container: "running" }, "off"],
    ["waking", { container: "starting" }, "waking"],
    ["kept on", { container: "running", keepOn: true, process: "busy" }, "keptOn"],
    ["working", { container: "running", process: "busy" }, "working"],
    ["running", { container: "running", process: "idle" }, "running"],
    ["sleeping (stopped)", { container: "stopped" }, "sleeping"],
    ["sleeping (not reported)", { container: null, keepOn: true }, "sleeping"],
  ] as const)("state: %s", (_row, change, state) => {
    expect(cloudState(agent(change as Partial<CloudAgent>))).toBe(state);
  });

  it("shows Keep on at once after this window turned it on, until the machine's report has had time to follow", () => {
    const stopped = agent({ agentId: "kept", container: "stopped", keepOn: true } as Partial<CloudAgent>);
    expect(cloudState(stopped)).toBe("sleeping");
    noteKeptOn("kept", 1_000);
    expect(cloudState(stopped, 1_000 + 5_000)).toBe("keptOn");
    expect(cloudState({ ...stopped, keepOn: false }, 1_000 + 5_000)).toBe("sleeping");
    expect(cloudState(stopped, 1_000 + KEEP_ON_SETTLE_MS + 1)).toBe("sleeping");
  });

  it("turns refusals into one line with a fix", () => {
    expect(cloudProblem({ code: "key_has_no_owner", status: 403, message: "x" }).fix).toBe("signIn");
    expect(cloudProblem({ code: "whatever", status: 402, message: "x" })).toEqual({ text: "Out of credits.", fix: "buyCredits" });
    expect(cloudProblem({ code: "no_credits", status: 402, message: "x" }).fix).toBe("buyCredits");
    expect(cloudProblem({ code: "model_api_only_key", status: 403, message: "x" })).toMatchObject({ fix: "signIn", text: expect.stringMatching(/cloud agent's own key/) });
    expect(cloudProblem({ code: "offline", status: 0, message: "x" }).fix).toBe("retry");
    expect(cloudProblem({ code: "agent_stopped", status: 409, message: "x" }).fix).toBe("turnOn");
    expect(cloudProblem({ code: "invalid_schedule", status: 422, message: "Interval too short." })).toEqual({ text: "Interval too short.", fix: null });
  });

  it("maps the form to the API's schedule and back", () => {
    expect(scheduleBody({ ...base, repeat: "interval", everyMinutes: 90 }, "UTC", "go", true)).toEqual({ intervalSeconds: 5400, prompt: "go", enabled: true });
    expect(scheduleBody({ ...base, repeat: "weekdays", time: "08:05" }, "Europe/Amsterdam", "go", true)).toEqual({ cron: "5 8 * * 1-5", timezone: "Europe/Amsterdam", prompt: "go", enabled: true });
    expect(scheduleBody({ ...base, repeat: "weekly", time: "18:00", days: [5, 1] }, "UTC", "go", false)).toMatchObject({ cron: "0 18 * * 1,5", enabled: false });
    expect(() => scheduleBody({ ...base, repeat: "interval", everyMinutes: 0.5 }, "UTC", "go", true)).toThrow(/between 1 and 10,080 minutes/);
    expect(() => scheduleBody({ ...base, repeat: "cron", cron: "0 8 * *" }, "UTC", "go", true)).toThrow(/five fields/);
    const common = { prompt: "go", enabled: true, nextAt: null, lastRun: null };
    expect(formOfSchedule({ kind: "cron", cron: "5 8 * * 1-5", timezone: "Asia/Tokyo", ...common }, base)).toMatchObject({ form: { repeat: "weekdays", time: "08:05" }, timeZone: "Asia/Tokyo" });
    expect(formOfSchedule({ kind: "cron", cron: "0 7 * * 0,6", timezone: "UTC", ...common }, base).form).toMatchObject({ repeat: "weekly", days: [0, 6] });
    expect(formOfSchedule({ kind: "cron", cron: "*/15 9-17 * * 1-5", timezone: "UTC", ...common }, base).form).toMatchObject({ repeat: "cron", cron: "*/15 9-17 * * 1-5" });
    expect(formOfSchedule({ kind: "interval", intervalSeconds: 3600, ...common }, base).form).toMatchObject({ repeat: "interval", everyMinutes: 60 });
    expect(scheduleSummary({ kind: "interval", intervalSeconds: 7200, ...common })).toBe("Every 2 hours");
    expect(scheduleSummary({ kind: "cron", cron: "0 8 * * *", timezone: "UTC", ...common })).toBe("Daily at 08:00 (UTC)");
  });

  it("says the last slot's outcome in plain words", () => {
    expect(lastRunLine({ at: "", outcome: "skipped_busy", runStatus: null }, "Tue 08:00")).toBe("Skipped Tue 08:00: still working on the previous turn");
    expect(lastRunLine({ at: "", outcome: "started", runStatus: "complete" }, "Tue 08:00")).toBe("Last run Tue 08:00: finished");
    expect(lastRunLine({ at: "", outcome: "skipped_new_reason", runStatus: null }, "Tue")).toBe("Last run Tue: skipped_new_reason");
  });

  it("merges history and the live stream by seq, and counts unsupported steps", () => {
    const run = { runId: "r1", state: "running", prompt: "hi", source: null, model: "m", startedAt: "2026-12-24T09:00:00Z", endedAt: null, turns: 0, costCredits: 0, live: true };
    let turns: CloudTurn[] = [{ run, events: [{ seq: 1, ts: 1, type: "run_start", runId: "r1", model: "m", prompt: "hi", attachments: [], restored: false }] }];
    turns = mergeEvents(turns, "r1", [{ seq: 2, ts: 2, type: "text", delta: "a" }, { seq: 1, ts: 1, type: "run_start", runId: "r1", model: "m", prompt: "hi", attachments: [], restored: false }]);
    turns = mergeEvents(turns, "r1", [{ seq: 2, ts: 2, type: "text", delta: "a" }, { seq: 3, ts: 3, type: "unsupported", kind: "new" }, { seq: 4, ts: 4, type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 5 }]);
    expect(turns[0]!.events.map((event) => event.seq)).toEqual([1, 2, 3, 4]);
    expect(turns[0]!.run).toMatchObject({ state: "complete", live: false });
    const view = turnOf(turns[0]!, 0);
    expect(view.unsupported).toBe(1);
    expect(view.turn.events.map((event) => event.type)).toEqual(["run_start", "text", "run_end"]);
    // A turn just sent shows its message before its first event.
    expect(turnOf({ run, events: [] }, 1).turn.events[0]).toMatchObject({ type: "run_start", prompt: "hi" });
  });

  it("knows a steer the platform delivered, so run_ended never sends it twice", () => {
    const run = { runId: "r1", state: "complete", prompt: "go", source: null, model: "m", startedAt: "2026-12-24T09:00:00Z", endedAt: null, turns: 1, costCredits: 0, live: false };
    const turns: CloudTurn[] = [{ run, events: [{ seq: 2, ts: 2, type: "user_message", text: "also this" }] }];
    expect(steerDelivered(turns, "r1", " also this ")).toBe(true);
    expect(steerDelivered(turns, "r1", "something else")).toBe(false);
    expect(steerDelivered(turns, "r2", "also this")).toBe(false);
  });

  it("shows an event the host sent twice (at-least-once) only once, by seq", () => {
    const run = { runId: "r1", state: "running", prompt: "go", source: null, model: "m", startedAt: "2026-12-24T09:00:00Z", endedAt: null, turns: 0, costCredits: 0, live: true };
    let turns: CloudTurn[] = [{ run, events: [] }];
    const steer = { seq: 3, ts: 3, type: "user_message" as const, text: "again" };
    turns = mergeEvents(turns, "r1", [steer]);
    turns = mergeEvents(turns, "r1", [steer, { seq: 4, ts: 4, type: "text", delta: "ok" }]);
    expect(turns[0]!.events.filter((event) => event.type === "user_message")).toHaveLength(1);
  });

  it("gives every file refusal one line, with a fix where one exists", () => {
    const fix = (code: string, status = 400) => cloudProblem({ code, status, message: "x" }).fix;
    for (const code of ["host_offline", "file_requests_busy", "host_refused", "host_timeout", "checksum_mismatch", "not_found"]) expect(fix(code)).toBe("retry");
    for (const code of ["invalid_path", "outside_workspace", "not_a_file", "not_a_directory", "too_large"]) expect(fix(code)).toBeNull();
    expect(fix("agent_stopped", 409)).toBe("turnOn");
    expect(cloudProblem({ code: "verification_required", status: 402, message: "x" })).toEqual({ text: "Verify a card to create cloud agents.", fix: "verify" });
    expect(cloudProblem({ code: "unavailable", status: 404, message: "x" }).text).toBe("This cloud session no longer exists.");
  });

  it("turns a tool's path into a workspace path under the agent's root, and nothing outside it", () => {
    const root = "/srv/cloud-agents/a1/work";
    expect(workspacePath(`${root}/notes/today.md`, root)).toBe("notes/today.md");
    expect(workspacePath("./src/app.ts", root)).toBe("src/app.ts");
    expect(workspacePath("/srv/cloud-agents/a2/work/secret.txt", root)).toBeNull();
    expect(workspacePath("/home/user/work/notes.md", root)).toBeNull();
    expect(workspacePath(`${root}/../up.txt`, root)).toBeNull();
    expect(workspacePath(`${root}/notes.md`, null)).toBeNull();
  });

  it("lists a cloud turn's written files as workspace paths for the files card", () => {
    const turn = { id: "r1", index: 0, events: [
      { seq: 1, ts: 1, type: "run_start", runId: "r1", model: "m", prompt: "go", attachments: [], restored: false },
      { seq: 2, ts: 2, type: "tool_start", id: "a", name: "write", args: { path: "/srv/cloud-agents/a1/work/notes/today.md" } },
      { seq: 3, ts: 3, type: "tool_end", id: "a", name: "write", isError: false, output: "ok", durationMs: 1 },
      { seq: 4, ts: 4, type: "tool_start", id: "b", name: "Edit", args: { file_path: "/srv/cloud-agents/a1/work/src/app.ts" } },
      { seq: 5, ts: 5, type: "tool_end", id: "b", name: "Edit", isError: false, output: "ok", durationMs: 1 },
      { seq: 6, ts: 6, type: "tool_start", id: "c", name: "write", args: { path: "/etc/hosts" } },
      { seq: 7, ts: 7, type: "tool_end", id: "c", name: "write", isError: false, output: "ok", durationMs: 1 },
    ] } as Turn;
    expect(turnFileChanges(turn, undefined, (path) => workspacePath(path, "/srv/cloud-agents/a1/work")).map((file) => file.path)).toEqual(["notes/today.md", "src/app.ts"]);
    // Without the cloud's paths, absolute paths stay out as before (a local chat's folder).
    expect(turnFileChanges(turn, undefined)).toEqual([]);
  });
});
