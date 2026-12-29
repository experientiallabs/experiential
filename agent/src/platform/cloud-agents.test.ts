import { afterEach, describe, expect, it } from "vitest";
import { nextCronSlot } from "../testing/fake-cloud-agents-cron.js";
import { type FakeCloudAgents, type FakeCloudAgentsOptions, startFakeCloudAgents } from "../testing/fake-cloud-agents.js";
import { CloudAgentsClient, CloudAgentsError, recommendedModel, type CloudAgent, type CloudRunEvent } from "./cloud-agents.js";
import { parseAgent } from "./cloud-agents-types.js";

const KEY = "xpl_test_secret_1234567890";
let fake: FakeCloudAgents | undefined;

async function setup(options: FakeCloudAgentsOptions = {}): Promise<{ fake: FakeCloudAgents; client: CloudAgentsClient }> {
  fake = await startFakeCloudAgents({ wakeMs: 20, stepMs: 1, ...options });
  return { fake, client: new CloudAgentsClient({ origin: fake.origin, apiKey: KEY }) };
}

afterEach(async () => {
  await fake?.close();
  fake = undefined;
});

const refusalOf = async (promise: Promise<unknown>): Promise<CloudAgentsError> => {
  const error = await promise.then(() => undefined, (caught: unknown) => caught);
  expect(error).toBeInstanceOf(CloudAgentsError);
  return error as CloudAgentsError;
};

async function collect(client: CloudAgentsClient, agentId: string, runId: string, after = 0) {
  const events: CloudRunEvent[] = [];
  const reconnects: number[] = [];
  await client.streamRun(agentId, runId, { after, onEvent: (event) => events.push(event), onReconnect: (last) => reconnects.push(last), backoffMs: 5 });
  return { events, reconnects };
}

const waitFor = async (check: () => boolean, ms = 3000) => {
  const deadline = Date.now() + ms;
  while (!check()) {
    if (Date.now() > deadline) throw new Error("timed out waiting");
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
};

const newAgent = (client: CloudAgentsClient, extra: Partial<Parameters<CloudAgentsClient["create"]>[0]> = {}) =>
  client.create({ name: "Daily digest", model: "claude-fable-5.1", ...extra });

describe("capabilities", () => {
  it("reports an enabled organization with limits", async () => {
    const { client } = await setup();
    const caps = await client.capabilities();
    expect(caps).toMatchObject({ enabled: true, canCreate: true, createBlockedReason: null, pricePerMinuteCredits: 0, idleStopSeconds: 300 });
    expect(caps.limits).toEqual({ nameChars: 80, instructionsChars: 20000, memoryChars: 100000, promptChars: 60000, steerChars: 20000, scheduleIntervalSeconds: { min: 60, max: 604800 } });
  });

  it("reports disabled outside early access, and every other route 404s with no code", async () => {
    const { fake, client } = await setup({ enabled: false });
    expect(await client.capabilities()).toEqual({ enabled: false, canCreate: false, createBlockedReason: null, verificationRequired: false, pricePerMinuteCredits: null, idleStopSeconds: null, limits: null });
    const error = await refusalOf(client.list());
    expect(error.status).toBe(404);
    expect(fake.requests.at(-1)).toMatchObject({ method: "GET", path: "/api/cloud-agents" });
    const raw = await fetch(`${fake.origin}/api/cloud-agents`, { headers: { authorization: `Bearer ${KEY}` } });
    expect(await raw.json()).toEqual({ error: "Not found" });
  });

  it("reads a 404 from /capabilities (an older server) as disabled", async () => {
    const { client } = await setup({ capabilitiesStatus: 404 });
    expect((await client.capabilities()).enabled).toBe(false);
  });

  it("reports why creating is blocked", async () => {
    const { client } = await setup({ createBlockedReason: "key_has_no_owner" });
    expect(await client.capabilities()).toMatchObject({ enabled: true, canCreate: false, createBlockedReason: "key_has_no_owner" });
  });
});

describe("create, read, update, delete", () => {
  it("creates an agent with every optional field and reads it back", async () => {
    const { fake, client } = await setup();
    const agent = await newAgent(client, { name: "  Daily \n  digest ", keepOn: true, instructions: "Be brief.", memory: "# Notes\n" });
    expect(agent).toMatchObject({
      name: "Daily digest", model: "claude-fable-5.1", desired: "running", process: null, container: "stopped", hostOnline: true, keepOn: true,
      activeRunId: null, lastError: null, stoppedForCredits: false, schedule: null, instructions: "Be brief.", memory: "# Notes\n", ownerUserId: "user-1",
    });
    expect(agent.agentId).toMatch(/^[0-9a-f-]{36}$/);
    const created = fake.calls("POST", "/api/cloud-agents")[0]!;
    expect(created.body).toEqual({ name: "  Daily \n  digest ", model: "claude-fable-5.1", keepOn: true, instructions: "Be brief.", memory: "# Notes\n" });
    expect(created.authorization).toBe(`Bearer ${KEY}`);
    expect(await client.get(agent.agentId)).toMatchObject({ agentId: agent.agentId, instructions: "Be brief.", memory: "# Notes\n" });
  });

  it("lists newest first with hasInstructions and hasMemory instead of the text", async () => {
    const { client } = await setup();
    const first = await newAgent(client, { instructions: "Be brief." });
    const second = await newAgent(client, { name: "Second", instructions: "" });
    const list = await client.list();
    expect(list.map((agent) => agent.agentId)).toEqual([second.agentId, first.agentId]);
    expect(list[1]).toMatchObject({ hasInstructions: true, hasMemory: false });
    expect(list[0]).toMatchObject({ hasInstructions: false });
    expect(list[0]!.instructions).toBeUndefined();
  });

  it("refuses ?scope=org for a member who is not an admin", async () => {
    const { client } = await setup();
    expect((await refusalOf(client.list("org"))).code).toBe("admin_required");
  });

  it.each([
    [{ name: "", model: "claude-fable-5.1" }, 422, "invalid_name"],
    [{ name: "x".repeat(81), model: "claude-fable-5.1" }, 422, "invalid_name"],
    [{ name: "A", model: "tiny-1" }, 403, "agent_model_restricted"],
    [{ name: "A", model: "unknown-model" }, 403, "agent_model_restricted"],
    [{ name: "A", model: "claude-fable-5.1", colour: "blue" }, 422, "invalid_body"],
    [{ name: "A", model: "claude-fable-5.1", seed: { messages: [] } }, 422, "seed_not_supported"],
    [{ name: "A", model: "claude-fable-5.1", schedule: { intervalSeconds: 30, prompt: "p", enabled: true } }, 422, "invalid_schedule"],
    [{ name: "A", model: "claude-fable-5.1", schedule: { intervalSeconds: 604801, prompt: "p", enabled: true } }, 422, "invalid_schedule"],
    [{ name: "A", model: "claude-fable-5.1", schedule: { intervalSeconds: 3600, cron: "0 8 * * *", prompt: "p", enabled: true } }, 422, "invalid_schedule"],
    [{ name: "A", model: "claude-fable-5.1", schedule: { intervalSeconds: 3600, timezone: "UTC", prompt: "p", enabled: true } }, 422, "invalid_schedule"],
    [{ name: "A", model: "claude-fable-5.1", schedule: { cron: "0 8 * *", timezone: "UTC", prompt: "p", enabled: true } }, 422, "invalid_schedule"],
    [{ name: "A", model: "claude-fable-5.1", schedule: { cron: "0 8 * * *", timezone: "Mars/Base", prompt: "p", enabled: true } }, 422, "invalid_schedule"],
    [{ name: "A", model: "claude-fable-5.1", schedule: { cron: "0 8 * * *", timezone: "UTC", prompt: "", enabled: true } }, 422, "invalid_schedule"],
  ])("refuses create %j with %i %s and creates nothing", async (body, status, code) => {
    const { fake, client } = await setup();
    const error = await refusalOf(client.create(body as never));
    expect([error.status, error.code]).toEqual([status, code]);
    expect(fake.agents()).toEqual([]);
  });

  it("refuses create with key_has_no_owner and shows such a key an empty list", async () => {
    const { client } = await setup({ createBlockedReason: "key_has_no_owner" });
    const error = await refusalOf(newAgent(client));
    expect([error.status, error.code]).toEqual([403, "key_has_no_owner"]);
    expect(await client.list()).toEqual([]);
  });

  it("renames, keeps on, and turns off and on (clearing stoppedForCredits)", async () => {
    const { fake, client } = await setup();
    const agent = await newAgent(client);
    expect(await client.update(agent.agentId, { name: "Renamed  agent", keepOn: true })).toMatchObject({ name: "Renamed agent", keepOn: true });
    fake.setAgentState(agent.agentId, { stoppedForCredits: true });
    expect(await client.update(agent.agentId, { desired: "stopped" })).toMatchObject({ desired: "stopped", stoppedForCredits: true });
    expect(await client.update(agent.agentId, { desired: "running" })).toMatchObject({ desired: "running", stoppedForCredits: false });
  });

  it("sets an interval schedule with nextAt, a cron schedule with nextAt, and null clears", async () => {
    const { client } = await setup();
    const agent = await newAgent(client, { instructions: "Be brief.", memory: "m" });
    const before = Date.now();
    const interval = await client.update(agent.agentId, { schedule: { intervalSeconds: 3600, prompt: "Check in", enabled: true } });
    expect(interval.schedule).toMatchObject({ kind: "interval", intervalSeconds: 3600, prompt: "Check in", enabled: true, lastRun: null });
    const next = Date.parse(interval.schedule!.nextAt!);
    expect(next).toBeGreaterThanOrEqual(before + 3_600_000 - 1000);
    expect(next).toBeLessThanOrEqual(Date.now() + 3_600_000 + 1000);
    // Editing only the prompt keeps nextAt.
    const reprompted = await client.update(agent.agentId, { schedule: { intervalSeconds: 3600, prompt: "Other", enabled: true } });
    expect(reprompted.schedule?.nextAt).toBe(interval.schedule?.nextAt);

    const cron = await client.update(agent.agentId, { schedule: { cron: "0 8 * * 1-5", timezone: "Europe/Amsterdam", prompt: "Inbox", enabled: true } });
    expect(cron.schedule).toMatchObject({ kind: "cron", cron: "0 8 * * 1-5", timezone: "Europe/Amsterdam" });
    const slot = new Date(cron.schedule!.nextAt!);
    expect(slot.getTime()).toBeGreaterThan(Date.now());
    const local = new Intl.DateTimeFormat("en-GB", { timeZone: "Europe/Amsterdam", weekday: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23" }).format(slot);
    expect(local).toMatch(/^(Mon|Tue|Wed|Thu|Fri) 08:00$/);

    const disabled = await client.update(agent.agentId, { schedule: { cron: "0 8 * * 1-5", timezone: "Europe/Amsterdam", prompt: "Inbox", enabled: false } });
    expect(disabled.schedule?.nextAt).toBeNull();

    const cleared = await client.update(agent.agentId, { schedule: null, instructions: null, memory: null });
    expect(cleared).toMatchObject({ schedule: null, instructions: null, memory: null });
  });

  it("refuses an empty PATCH and a null name", async () => {
    const { client } = await setup();
    const agent = await newAgent(client);
    expect((await refusalOf(client.update(agent.agentId, {}))).code).toBe("invalid_body");
    expect((await refusalOf(client.update(agent.agentId, { name: null } as never))).code).toBe("invalid_name");
  });

  it("deletes an agent; it is then not found", async () => {
    const { client } = await setup();
    const agent = await newAgent(client);
    await client.remove(agent.agentId);
    const error = await refusalOf(client.get(agent.agentId));
    expect([error.status, error.code]).toEqual([404, "agent_not_found"]);
  });
});

describe("workspace root", () => {
  it("reads workspaceRoot from list and detail, and tolerates an older server without it", async () => {
    const { client } = await setup();
    const made = await client.create({ name: "Rooted", model: "claude-fable-5.1" });
    expect(made.workspaceRoot).toBe(`/srv/cloud-agents/${made.agentId}/work`);
    expect((await client.get(made.agentId)).workspaceRoot).toBe(made.workspaceRoot);
    expect((await client.list())[0]!.workspaceRoot).toBe(made.workspaceRoot);
    expect(parseAgent({ ...JSON.parse(JSON.stringify(made)), workspaceRoot: undefined }).workspaceRoot).toBeNull();
    expect(parseAgent({ ...JSON.parse(JSON.stringify(made)), workspaceRoot: "/srv/x/work/" }).workspaceRoot).toBe("/srv/x/work");
  });
});

describe("cron slots", () => {
  it("computes weekday, DST and step slots in the zone's wall clock", () => {
    // Tuesday 2026-12-22 09:00 Amsterdam (08:00Z) -> Wednesday 08:00 local = 07:00Z.
    expect(new Date(nextCronSlot("0 8 * * 1-5", "Europe/Amsterdam", Date.parse("2026-12-22T08:00:00Z"))!).toISOString()).toBe("2026-12-23T07:00:00.000Z");
    // Friday evening -> Monday.
    expect(new Date(nextCronSlot("0 8 * * 1-5", "Europe/Amsterdam", Date.parse("2026-12-25T18:00:00Z"))!).toISOString()).toBe("2026-12-28T07:00:00.000Z");
    // Summer time: 08:00 CEST = 06:00Z.
    expect(new Date(nextCronSlot("0 8 * * *", "Europe/Amsterdam", Date.parse("2026-07-01T00:00:00Z"))!).toISOString()).toBe("2026-07-01T06:00:00.000Z");
    // 02:30 does not exist on 2027-03-14 in New York: the next slot is the day after.
    expect(new Date(nextCronSlot("30 2 * * *", "America/New_York", Date.parse("2027-03-14T05:00:00Z"))!).toISOString()).toBe("2027-03-15T06:30:00.000Z");
    // 01:30 repeats on 2026-11-01 in New York: fires once, at the earlier instant (EDT).
    expect(new Date(nextCronSlot("30 1 * * *", "America/New_York", Date.parse("2026-11-01T04:00:00Z"))!).toISOString()).toBe("2026-11-01T05:30:00.000Z");
    expect(new Date(nextCronSlot("*/15 * * * *", "UTC", Date.parse("2026-12-24T10:07:00Z"))!).toISOString()).toBe("2026-12-24T10:15:00.000Z");
    // Day of week 7 is Sunday too.
    expect(new Date(nextCronSlot("0 0 * * 7", "UTC", Date.parse("2026-12-24T00:00:00Z"))!).toISOString()).toBe("2026-12-27T00:00:00.000Z");
  });
});

describe("runs", () => {
  it("starts a run that wakes the container, streams it end to end, and settles the agent", async () => {
    const { fake, client } = await setup({ wakeMs: 60 });
    const agent = await newAgent(client);
    const run = await client.startRun(agent.agentId, "hello");
    expect(run).toMatchObject({ state: "starting", prompt: "hello", source: null, model: "claude-fable-5.1", live: true, endedAt: null });
    expect(fake.calls("POST", `/api/cloud-agents/${agent.agentId}/runs`)[0]!.body).toEqual({ prompt: "hello" });
    expect(await client.get(agent.agentId)).toMatchObject({ activeRunId: run.runId, container: "starting", process: "starting" });
    const { events } = await collect(client, agent.agentId, run.runId);
    expect(events.map((event) => event.type)).toEqual(["run_start", "thinking", "text", "text", "text", "turn", "run_end"]);
    expect(events.map((event) => event.seq)).toEqual([1, 2, 3, 4, 5, 6, 7]);
    expect(events[0]).toMatchObject({ type: "run_start", runId: run.runId, model: "claude-fable-5.1", prompt: "hello" });
    expect(events.filter((event) => event.type === "text").map((event) => (event as { delta: string }).delta).join("")).toBe("Done: hello");
    expect(events.at(-1)).toMatchObject({ type: "run_end", status: "complete", turns: 1 });
    const after = await client.get(agent.agentId);
    expect(after).toMatchObject({ activeRunId: null, container: "running", process: "idle" });
  });

  it("resumes a stream the server closed mid-turn without losing or repeating events", async () => {
    const { fake, client } = await setup();
    const agent = await newAgent(client);
    fake.scriptNextRun(agent.agentId, [
      { type: "text", delta: "one " },
      { type: "text", delta: "two " },
      { wait: 30 },
      { closeStream: true },
      // Emitted while no stream is open (the client waits the server's `retry` before reconnecting).
      { type: "tool_start", id: "t1", name: "bash", args: { command: "ls" } },
      { wait: 1500 },
      // Streamed live on the resumed connection.
      { type: "tool_end", id: "t1", name: "bash", isError: false, output: "a", durationMs: 3 },
      { type: "text", delta: "three" },
      { type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 0 },
    ]);
    const run = await client.startRun(agent.agentId, "go");
    const { events, reconnects } = await collect(client, agent.agentId, run.runId);
    expect(events.map((event) => event.seq)).toEqual([1, 2, 3, 4, 5, 6, 7]);
    expect(events.map((event) => event.type)).toEqual(["run_start", "text", "text", "tool_start", "tool_end", "text", "run_end"]);
    expect(reconnects).toEqual([3]);
    const resumed = fake.calls("GET", `/api/cloud-agents/${agent.agentId}/runs/${run.runId}/events`).slice(1);
    expect(resumed.map((request) => request.query.after)).toEqual(reconnects.map(String));
  });

  it("replays a finished run from ?after and closes", async () => {
    const { client } = await setup();
    const agent = await newAgent(client);
    const run = await client.startRun(agent.agentId, "x");
    await collect(client, agent.agentId, run.runId);
    const { events, reconnects } = await collect(client, agent.agentId, run.runId, 4);
    expect(events.map((event) => event.seq)).toEqual([5, 6, 7]);
    expect(reconnects).toEqual([]);
  });

  it("shows a steer as user_message, then refuses one on a finished turn", async () => {
    const { fake, client } = await setup();
    const agent = await newAgent(client);
    fake.scriptNextRun(agent.agentId, [{ type: "text", delta: "working" }, { hold: true }, { type: "text", delta: "ok" }]);
    const run = await client.startRun(agent.agentId, "go");
    const events: CloudRunEvent[] = [];
    const streaming = client.streamRun(agent.agentId, run.runId, { onEvent: (event) => events.push(event), backoffMs: 5 });
    await waitFor(() => events.some((event) => event.type === "text"));
    await client.steer(agent.agentId, run.runId, "also banana");
    expect(fake.calls("POST", `/api/cloud-agents/${agent.agentId}/runs/${run.runId}/steer`)[0]!.body).toEqual({ text: "also banana" });
    fake.release(agent.agentId);
    await streaming;
    expect(events.map((event) => event.type)).toEqual(["run_start", "text", "user_message", "text", "run_end"]);
    expect(events[2]).toMatchObject({ type: "user_message", text: "also banana" });
    const error = await refusalOf(client.steer(agent.agentId, run.runId, "late"));
    expect([error.status, error.code]).toEqual([409, "run_ended"]);
  });

  it("stops a live turn with run_end aborted; stopping again is a no-op", async () => {
    const { fake, client } = await setup();
    const agent = await newAgent(client);
    fake.scriptNextRun(agent.agentId, [{ type: "tool_start", id: "t", name: "bash", args: { command: "sleep 100" } }, { hold: true }]);
    const run = await client.startRun(agent.agentId, "go");
    const events: CloudRunEvent[] = [];
    const streaming = client.streamRun(agent.agentId, run.runId, { onEvent: (event) => events.push(event), backoffMs: 5 });
    await waitFor(() => events.some((event) => event.type === "tool_start"));
    await client.stop(agent.agentId, run.runId);
    await streaming;
    expect(events.at(-1)).toMatchObject({ type: "run_end", status: "aborted" });
    await client.stop(agent.agentId, run.runId);
    expect((await client.history(agent.agentId)).turns[0]!.run).toMatchObject({ state: "aborted", live: false });
  });

  it("turning the agent off aborts its turn; a message then answers agent_stopped", async () => {
    const { fake, client } = await setup();
    const agent = await newAgent(client);
    fake.scriptNextRun(agent.agentId, [{ hold: true }]);
    const run = await client.startRun(agent.agentId, "go");
    await waitFor(() => fake.runs(agent.agentId)[0]!.events.length > 0);
    expect(await client.update(agent.agentId, { desired: "stopped" })).toMatchObject({ desired: "stopped", activeRunId: null, container: "stopped" });
    expect(fake.runs(agent.agentId)[0]!.events.at(-1)).toMatchObject({ type: "run_end", status: "aborted" });
    expect(fake.runs(agent.agentId)[0]!.run).toMatchObject({ runId: run.runId, state: "aborted" });
    const error = await refusalOf(client.startRun(agent.agentId, "again"));
    expect([error.status, error.code]).toEqual([409, "agent_stopped"]);
  });

  it("refuses a second message while a turn works (409 run_active)", async () => {
    const { fake, client } = await setup();
    const agent = await newAgent(client);
    fake.scriptNextRun(agent.agentId, [{ hold: true }]);
    await client.startRun(agent.agentId, "go");
    const error = await refusalOf(client.startRun(agent.agentId, "again"));
    expect([error.status, error.code]).toEqual([409, "run_active"]);
  });

  it("answers run_not_found for an unknown run, on the stream too", async () => {
    const { client } = await setup();
    const agent = await newAgent(client);
    expect((await refusalOf(client.steer(agent.agentId, "nope", "x"))).code).toBe("run_not_found");
    expect((await refusalOf(collect(client, agent.agentId, "nope"))).code).toBe("run_not_found");
  });

  it("passes a one-off failure through failNext (402 insufficient_credits)", async () => {
    const { fake, client } = await setup();
    const agent = await newAgent(client);
    fake.failNext("POST", "/api/cloud-agents/*/runs", 402, { error: "Not enough credits", code: "insufficient_credits" });
    const error = await refusalOf(client.startRun(agent.agentId, "go"));
    expect([error.status, error.code, error.message]).toEqual([402, "insufficient_credits", "Not enough credits"]);
    expect((await client.startRun(agent.agentId, "go")).state).toBe("starting");
  });

  it("keeps the contract's newer refusal codes: 402 no_credits and 403 model_api_only_key", async () => {
    const { fake, client } = await setup();
    const agent = await newAgent(client);
    fake.failNext("POST", "/api/cloud-agents/*/runs", 402, { error: "Add credits, then send it again.", code: "no_credits" });
    expect(await refusalOf(client.startRun(agent.agentId, "go"))).toMatchObject({ status: 402, code: "no_credits" });
    fake.failNext("GET", "/api/cloud-agents", 403, { error: "This key calls only the model API.", code: "model_api_only_key" });
    expect(await refusalOf(client.list())).toMatchObject({ status: 403, code: "model_api_only_key" });
  });

  it("shows an event a reconnect delivers again (at-least-once) once, by seq", async () => {
    const { fake, client } = await setup();
    const agent = await newAgent(client);
    fake.scriptNextRun(agent.agentId, [{ type: "text", delta: "a" }, { closeStream: true }, { type: "text", delta: "b" }]);
    const run = await client.startRun(agent.agentId, "go");
    const seen: number[] = [];
    // Resume from before the last event seen: the replay overlaps, and nothing shows twice.
    await client.streamRun(agent.agentId, run.runId, { backoffMs: 5, onEvent: (event) => seen.push(event.seq) });
    const again: number[] = [];
    await client.streamRun(agent.agentId, run.runId, { after: 1, backoffMs: 5, onEvent: (event) => again.push(event.seq) });
    expect(new Set(seen).size).toBe(seen.length);
    expect(again).toEqual(seen.filter((seq) => seq > 1));
  }, 15_000);

  it("ends a forced run with the given status and error event", async () => {
    const { fake, client } = await setup();
    const agent = await newAgent(client);
    fake.forceRunStatus(agent.agentId, "error", "agent_crashed", "Claude Code crashed.");
    const run = await client.startRun(agent.agentId, "go");
    const { events } = await collect(client, agent.agentId, run.runId);
    expect(events.map((event) => event.type)).toEqual(["run_start", "error", "run_end"]);
    expect(events[1]).toMatchObject({ message: "Claude Code crashed.", code: "agent_crashed" });
    expect(events[2]).toMatchObject({ status: "error" });
  });

  it("fires a schedule as a run with source schedule and records lastRun", async () => {
    const { fake, client } = await setup();
    const agent = await newAgent(client, { schedule: { intervalSeconds: 600, prompt: "Tick", enabled: true } });
    const runId = fake.fireSchedule(agent.agentId)!;
    await collect(client, agent.agentId, runId);
    const read = await client.get(agent.agentId);
    expect(read.schedule?.lastRun).toMatchObject({ outcome: "started", runStatus: "complete" });
    expect((await client.history(agent.agentId)).turns[0]!.run).toMatchObject({ source: "schedule", prompt: "Tick" });
    fake.setLastRun(agent.agentId, { at: "2026-12-23T07:00:00Z", outcome: "skipped_offline", runStatus: null });
    expect((await client.get(agent.agentId)).schedule?.lastRun).toEqual({ at: "2026-12-23T07:00:00Z", outcome: "skipped_offline", runStatus: null });
  });
});

describe("history and usage", () => {
  it("pages turns oldest first with before/hasEarlier and includes the live turn", async () => {
    const { fake, client } = await setup();
    const agent = await newAgent(client);
    const runIds: string[] = [];
    for (const prompt of ["a", "b", "c"]) {
      const run = await client.startRun(agent.agentId, prompt);
      await collect(client, agent.agentId, run.runId);
      runIds.push(run.runId);
    }
    fake.scriptNextRun(agent.agentId, [{ type: "text", delta: "so far" }, { hold: true }]);
    const live = await client.startRun(agent.agentId, "d");
    await waitFor(() => fake.runs(agent.agentId)[3]!.events.length >= 2);

    const page = await client.history(agent.agentId, { limit: 2 });
    expect(page.turns.map((turn) => turn.run.prompt)).toEqual(["c", "d"]);
    expect(page.hasEarlier).toBe(true);
    expect(page.before).toBe(runIds[2]);
    expect(page.turns[0]!.events.map((event) => event.type)).toEqual(["run_start", "thinking", "text", "text", "text", "turn", "run_end"]);
    expect(page.turns[1]!.run).toMatchObject({ runId: live.runId, live: true, state: "running" });
    expect(page.turns[1]!.events.map((event) => event.type)).toEqual(["run_start", "text"]);

    const earlier = await client.history(agent.agentId, { limit: 2, before: page.before });
    expect(earlier.turns.map((turn) => turn.run.prompt)).toEqual(["a", "b"]);
    expect(earlier.hasEarlier).toBe(false);
    expect(fake.requests.at(-1)?.query).toEqual({ limit: "2", before: runIds[2] });

    // The live turn resumes from its last rendered seq.
    const events: CloudRunEvent[] = [];
    const streaming = client.streamRun(agent.agentId, live.runId, { after: 2, onEvent: (event) => events.push(event), backoffMs: 5 });
    fake.release(agent.agentId);
    await streaming;
    expect(events.map((event) => event.seq)).toEqual([3]);
    expect((await client.history(agent.agentId)).turns).toHaveLength(4);
  });

  it("refuses an out-of-range limit", async () => {
    const { client } = await setup();
    const agent = await newAgent(client);
    expect((await refusalOf(client.history(agent.agentId, { limit: 21 }))).status).toBe(422);
  });

  it("reads usage per window, with configurable figures and a null tokens leg", async () => {
    const { fake, client } = await setup();
    const agent = await newAgent(client);
    const usage = await client.usage(agent.agentId, "7d");
    expect(usage.window).toBe("7d");
    expect(Date.now() - Date.parse(usage.since)).toBeGreaterThan(6.9 * 86_400_000);
    expect(usage.container.billedMinutes).toBe(124);
    fake.setUsage(agent.agentId, { tokens: null, container: { seconds: 60, billedMinutes: 1, credits: 5, segments: 1, openSegments: 0, pricePerMinuteCredits: 5 } });
    expect(await client.usage(agent.agentId, "24h")).toMatchObject({ window: "24h", tokens: null, container: { credits: 5, pricePerMinuteCredits: 5 } });
  });
});

describe("models, auth and transport", () => {
  it("offers only agent-allowed models; the recommended one is rank 1", async () => {
    const { fake, client } = await setup();
    const models = await client.models();
    expect(models).toEqual([{ slug: "claude-fable-5.1", name: "Claude Fable 5.1", rank: 1 }, { slug: "gpt-5.5", name: "GPT-5.5", rank: 2 }]);
    expect(recommendedModel(models)?.slug).toBe("claude-fable-5.1");
    fake.setModels([{ slug: "b", display_name: "", playground_agent_allowed: true, preferred_rank: 5 }, { slug: "a", display_name: "A", playground_agent_allowed: true, preferred_rank: 3 }]);
    expect(recommendedModel(await client.models())).toEqual({ slug: "a", name: "A", rank: 3 });
    // The catalog is paged (500 a page by default, 1000 at most): a model past the first page is still offered.
    fake.setModels([...Array.from({ length: 1_100 }, (_, index) => ({ slug: `m-${index}`, display_name: `M ${index}` })),
      { slug: "speech", playground_agent_allowed: true, input_modalities: ["text"], output_modalities: ["audio"], supported_params: {} }]);
    const all = await client.models();
    expect(all).toHaveLength(1_100);
    expect(all.at(-1)).toEqual({ slug: "m-1099", name: "M 1099", rank: null });
  });

  it("sends the key as Bearer on every call and never puts it in an error", async () => {
    const { fake, client } = await setup();
    await client.capabilities();
    await client.list();
    expect(fake.requests.every((request) => request.authorization === `Bearer ${KEY}`)).toBe(true);
    fake.failNext("GET", "/api/cloud-agents", 500, { error: `upstream rejected ${KEY}` });
    const error = await refusalOf(client.list());
    expect(error.message).not.toContain(KEY);
    expect(error.message).toContain("[redacted key]");
  });

  it("answers 401 key_required without an organization key", async () => {
    const { client: _unused } = await setup();
    const client = new CloudAgentsClient({ origin: fake!.origin, apiKey: "xpladmin_nope" });
    const error = await refusalOf(client.list());
    expect([error.status, error.code]).toEqual([401, "key_required"]);
    expect(error.message).not.toContain("xpladmin_nope");
  });

  it("reports an unreachable host as code offline without the key", async () => {
    const { fake: server } = await setup();
    const origin = server.origin;
    await server.close();
    fake = undefined;
    const client = new CloudAgentsClient({ origin, apiKey: KEY });
    const error = await refusalOf(client.list());
    expect([error.status, error.code]).toEqual([0, "offline"]);
    expect(error.message).not.toContain(KEY);
  });

  it("holds a run queued while the host is offline and plays it when it returns", async () => {
    const { fake, client } = await setup();
    const agent: CloudAgent = await newAgent(client);
    fake.setAgentState(agent.agentId, { hostOnline: false });
    const run = await client.startRun(agent.agentId, "go");
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(fake.runs(agent.agentId)[0]!.events).toEqual([]);
    expect(await client.get(agent.agentId)).toMatchObject({ hostOnline: false, container: "stopped" });
    fake.setAgentState(agent.agentId, { hostOnline: true });
    const { events } = await collect(client, agent.agentId, run.runId);
    expect(events.at(-1)).toMatchObject({ type: "run_end", status: "complete" });
  });
});
