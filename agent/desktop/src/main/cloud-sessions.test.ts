import { afterEach, describe, expect, it } from "vitest";
import { startFakeCloudAgents, type FakeCloudAgents } from "../../../src/testing/fake-cloud-agents.js";
import type { CloudEvent } from "../cloud-types.js";
import { CLOUD_ORIGIN_ENV, CloudSessions, failureOf, transitional } from "./cloud-sessions.js";

let fake: FakeCloudAgents | undefined;
let sessions: CloudSessions | undefined;
afterEach(async () => { sessions?.dispose(); await fake?.close(); fake = undefined; sessions = undefined; });

function host(origin: string, key = "xpl_member_key", events: CloudEvent[] = []) {
  let apiKey = key;
  sessions = new CloudSessions({
    gateway: async () => ({ kind: "hosted", baseUrl: `${origin}/v1`, apiKey }),
    emit: (event) => events.push(event), env: {}, backoffMs: 10,
  });
  return { api: sessions.api(), events, setKey: (next: string) => { apiKey = next; } };
}
const until = async (check: () => boolean, ms = 5000) => {
  const end = Date.now() + ms;
  while (!check()) { if (Date.now() > end) throw new Error("timed out"); await new Promise((resolve) => setTimeout(resolve, 10)); }
};

describe("cloud sessions host", () => {
  it("reads the platform origin from the hosted gateway, sends the key, and keeps refusal codes", async () => {
    fake = await startFakeCloudAgents({ createBlockedReason: "key_has_no_owner" });
    const { api } = host(fake.origin);
    const capabilities = await api.capabilities();
    expect(capabilities).toMatchObject({ ok: true, value: { enabled: true, canCreate: false, createBlockedReason: "key_has_no_owner" } });
    const refused = await api.create({ name: "x", model: "claude-fable-5.1" });
    expect(refused).toMatchObject({ ok: false, error: { code: "key_has_no_owner", status: 403 } });
    expect(fake.requests.every((request) => request.authorization === "Bearer xpl_member_key")).toBe(true);
  });

  it("answers not_signed_in when there is no login, and the env origin wins", async () => {
    const signedOut = new CloudSessions({ gateway: async () => { throw new Error("Sign in"); }, emit: () => {}, env: {} });
    expect(await signedOut.api().list()).toMatchObject({ ok: false, error: { code: "not_signed_in" } });
    fake = await startFakeCloudAgents();
    sessions = new CloudSessions({ gateway: async () => ({ kind: "hosted", baseUrl: "http://127.0.0.1:1/v1", apiKey: "xpl_k" }), emit: () => {}, env: { [CLOUD_ORIGIN_ENV]: fake.origin } });
    expect(await sessions.api().capabilities()).toMatchObject({ ok: true, value: { enabled: true } });
  });

  it("streams a turn to the window through an early close, once, and announces its end", async () => {
    fake = await startFakeCloudAgents();
    const { api, events } = host(fake.origin);
    const created = await api.create({ name: "Digest", model: "claude-fable-5.1" });
    if (!created.ok) throw new Error(created.error.message);
    const id = created.value.agent.agentId;
    fake.scriptNextRun(id, [{ type: "text", delta: "one " }, { closeStream: true }, { type: "text", delta: "two" }]);
    const run = await api.send(id, "go");
    if (!run.ok) throw new Error(run.error.message);
    await until(() => events.some((event) => event.type === "cloud-stream" && event.state === "ended"));
    const text = events.flatMap((event) => event.type === "cloud-events" ? event.events : []).flatMap((event) => event.type === "text" ? [event.delta] : []).join("");
    expect(text).toBe("one two");
    const seqs = events.flatMap((event) => event.type === "cloud-events" ? event.events.map((entry) => entry.seq) : []);
    expect(new Set(seqs).size).toBe(seqs.length);
    expect(events.some((event) => event.type === "cloud-agents")).toBe(true);
  }, 15_000);

  it("sends the first message right after create (context the API cannot seed)", async () => {
    fake = await startFakeCloudAgents();
    const { api } = host(fake.origin);
    const created = await api.create({ name: "Moved", model: "claude-fable-5.1" }, "Context: earlier talk");
    expect(created.ok && created.value.runId).toBeTruthy();
    expect(fake.calls("POST", "/api/cloud-agents").length).toBe(1);
    expect(fake.requests.find((request) => request.method === "POST" && request.path.endsWith("/runs"))?.body).toEqual({ prompt: "Context: earlier talk" });
  });

  it("knows which states are worth polling soon", () => {
    const agent = { activeRunId: null, container: "stopped", process: null } as never;
    expect(transitional(agent)).toBe(false);
    expect(transitional({ ...(agent as object), container: "starting" } as never)).toBe(true);
    expect(failureOf(new Error("boom"))).toEqual({ code: "failed", status: 0, message: "boom" });
  });
});
