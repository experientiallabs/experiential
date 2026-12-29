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
    emit: (event) => events.push(event), env: {}, platformUrl: "https://platform.test", backoffMs: 10,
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
    const signedOut = new CloudSessions({ gateway: async () => { throw new Error("Sign in"); }, emit: () => {}, env: {}, platformUrl: "https://platform.test" });
    expect(await signedOut.api().list()).toMatchObject({ ok: false, error: { code: "not_signed_in" } });
    fake = await startFakeCloudAgents();
    sessions = new CloudSessions({ gateway: async () => ({ kind: "hosted", baseUrl: "http://127.0.0.1:1/v1", apiKey: "xpl_k" }), emit: () => {}, env: { [CLOUD_ORIGIN_ENV]: fake.origin }, platformUrl: "https://platform.test" });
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
    // Just kept on: the platform starts it within a minute, so the state is read again soon (not at the idle poll).
    expect(transitional({ ...(agent as object), keepOn: true, hostOnline: true, desired: "running" } as never)).toBe(true);
    expect(transitional({ ...(agent as object), keepOn: true, hostOnline: false, desired: "running" } as never)).toBe(false);
    expect(failureOf(new Error("boom"))).toEqual({ code: "failed", status: 0, message: "boom" });
  });

  it("opens a cloud file checked against its sha256, saves it where chosen, and refuses a copy that does not match", async () => {
    fake = await startFakeCloudAgents({ wakeMs: 5 });
    const written: { path: string; bytes: Uint8Array }[] = [];
    const opened: string[] = [];
    sessions = new CloudSessions({ gateway: async () => ({ kind: "hosted", baseUrl: `${fake!.origin}/v1`, apiKey: "xpl_member" }), emit: () => {}, env: {},
      saveTo: async (name) => `/tmp/saved-${name}`, writeFile: async (path, bytes) => { written.push({ path, bytes }); },
      openExternal: async (url) => { opened.push(url); }, platformUrl: "https://platform.test/" });
    const api = sessions.api();
    const made = await api.create({ name: "Files", model: "claude-fable-5.1" });
    if (!made.ok) throw new Error(made.error.message);
    const id = made.value.agent.agentId;
    fake.setFiles(id, { "notes/today.md": "# Today", "logo.png": new Uint8Array([137, 80, 78, 71]), "data.bin": new Uint8Array([1, 2, 3]) });
    expect(await api.files(id)).toMatchObject({ ok: true, value: { entries: [{ path: "data.bin" }, { path: "logo.png" }, { path: "notes", type: "dir" }] } });
    expect(await api.openFile(id, "notes/today.md")).toMatchObject({ ok: true, value: { name: "today.md", text: "# Today" } });
    expect(await api.openFile(id, "logo.png")).toMatchObject({ ok: true, value: { image: expect.stringMatching(/^data:image\/png;base64,/) } });
    // A type the app cannot show comes back as facts only, nothing downloaded.
    expect(await api.openFile(id, "data.bin")).toMatchObject({ ok: true, value: { name: "data.bin", size: 3 } });
    expect(await api.saveFile(id, "data.bin")).toEqual({ ok: true, value: "/tmp/saved-data.bin" });
    expect([...written[0]!.bytes]).toEqual([1, 2, 3]);
    fake.corruptNextDownload(id);
    expect(await api.saveFile(id, "data.bin")).toMatchObject({ ok: false, error: { code: "checksum_mismatch" } });
    expect(written).toHaveLength(1);
    expect(await api.openFile(id, "missing.txt")).toMatchObject({ ok: false, error: { code: "not_found", status: 404 } });
    expect(await api.openVerification()).toEqual({ ok: true, value: null });
    expect(opened).toEqual(["https://platform.test/credits?add-card=1"]);
  }, 15_000);
});
