import { createHash } from "node:crypto";
import { afterEach, describe, expect, it } from "vitest";
import { type FakeCloudAgents, type FakeCloudAgentsOptions, startFakeCloudAgents } from "../testing/fake-cloud-agents.js";
import { CloudAgentsClient, CloudAgentsError, downloadCloudFile } from "./cloud-agents.js";

const KEY = "xpl_test_secret_1234567890";
let fake: FakeCloudAgents | undefined;

async function setup(options: FakeCloudAgentsOptions = {}) {
  fake = await startFakeCloudAgents({ wakeMs: 20, stepMs: 1, ...options });
  const client = new CloudAgentsClient({ origin: fake.origin, apiKey: KEY });
  const agent = await client.create({ name: "Files", model: "claude-fable-5.1" });
  return { fake, client, agentId: agent.agentId };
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
const codeOf = async (promise: Promise<unknown>) => { const error = await refusalOf(promise); return [error.status, error.code]; };

const WORKSPACE = {
  "README.md": "# Hello\n",
  "notes/today.md": "today",
  "notes/b.txt": "b",
  "src/app.ts": "export {};\n",
  "src/lib/util.ts": "x",
  ".git/HEAD": "ref: refs/heads/main\n",
  "node_modules/pkg/index.js": "module.exports = 1;",
  "empty/": "",
  "logo.png": new Uint8Array([0x89, 0x50, 0x4e, 0x47]),
};

describe("listing", () => {
  it("lists the workspace root and a subdirectory sorted by name, dirs at 4096", async () => {
    const { fake, client, agentId } = await setup();
    fake.setFiles(agentId, WORKSPACE, 1_766_567_000_000);
    const root = await client.files(agentId);
    expect(root).toMatchObject({ dir: "", recursive: false, truncated: false });
    expect(root.entries.map((entry) => [entry.path, entry.type])).toEqual([
      [".git", "dir"], ["README.md", "file"], ["empty", "dir"], ["logo.png", "file"], ["node_modules", "dir"], ["notes", "dir"], ["src", "dir"],
    ]);
    expect(root.entries.find((entry) => entry.path === "notes")).toEqual({ path: "notes", type: "dir", size: 4096, mtimeMs: 1_766_567_000_000 });
    expect(root.entries.find((entry) => entry.path === "README.md")?.size).toBe(8);
    const src = await client.files(agentId, { dir: "src" });
    expect(src.dir).toBe("src");
    expect(src.entries.map((entry) => entry.path)).toEqual(["src/app.ts", "src/lib"]);
    expect((await client.files(agentId, { dir: "empty" })).entries).toEqual([]);
    expect((await client.files(agentId, { dir: "src/lib/../" })).entries.map((entry) => entry.path)).toEqual(["src/app.ts", "src/lib"]);
    expect(fake.calls("GET", `/api/cloud-agents/${agentId}/files`).at(-1)?.query).toEqual({ dir: "src/lib/../" });
  });

  it("lists recursively: files only, breadth first, skipping .git and node_modules", async () => {
    const { fake, client, agentId } = await setup();
    fake.setFiles(agentId, WORKSPACE);
    const all = await client.files(agentId, { recursive: true });
    expect(all.recursive).toBe(true);
    expect(all.entries.map((entry) => entry.path)).toEqual(["README.md", "logo.png", "notes/b.txt", "notes/today.md", "src/app.ts", "src/lib/util.ts"]);
    expect(all.entries.every((entry) => entry.type === "file")).toBe(true);
    expect(fake.calls("GET", `/api/cloud-agents/${agentId}/files`).at(-1)?.query).toEqual({ recursive: "true" });
    expect((await client.files(agentId, { dir: "src", recursive: true })).entries.map((entry) => entry.path)).toEqual(["src/app.ts", "src/lib/util.ts"]);
  });

  it("truncates past 500 entries, flat and recursive", async () => {
    const { fake, client, agentId } = await setup();
    const many: Record<string, string> = {};
    for (let index = 0; index < 501; index += 1) many[`big/f${String(index).padStart(3, "0")}.txt`] = "";
    fake.setFiles(agentId, many);
    const flat = await client.files(agentId, { dir: "big" });
    expect([flat.entries.length, flat.truncated, flat.entries[0]?.path, flat.entries.at(-1)?.path]).toEqual([500, true, "big/f000.txt", "big/f499.txt"]);
    const deep = await client.files(agentId, { recursive: true });
    expect([deep.entries.length, deep.truncated]).toEqual([500, true]);
    fake.setFiles(agentId, Object.fromEntries(Object.entries(many).slice(0, 500)));
    expect((await client.files(agentId, { dir: "big" })).truncated).toBe(false);
  });

  it("refuses a file as a directory and a missing directory", async () => {
    const { fake, client, agentId } = await setup();
    fake.setFiles(agentId, WORKSPACE);
    expect(await codeOf(client.files(agentId, { dir: "README.md" }))).toEqual([400, "not_a_directory"]);
    expect(await codeOf(client.files(agentId, { dir: "nope" }))).toEqual([404, "not_found"]);
  });
});

describe("path checks, agent state and the machine's refusals", () => {
  it("answers 422 invalid_path before anything is asked (no wake)", async () => {
    const { fake, client, agentId } = await setup();
    fake.setAgentState(agentId, { hostOnline: false });
    for (const dir of ["../x", "a/../../x", "/etc", "a\0b", "a".repeat(1025)]) {
      expect(await codeOf(client.files(agentId, { dir }))).toEqual([422, "invalid_path"]);
    }
    expect(await codeOf(client.fileContent(agentId, "../secret"))).toEqual([422, "invalid_path"]);
    expect(await codeOf(client.fileContent(agentId, ""))).toEqual([422, "invalid_path"]);
    expect(fake.wakes).toEqual([]);
  });

  it("answers outside_workspace for a path that resolves out, and for what is below it", async () => {
    const { fake, client, agentId } = await setup();
    fake.setFiles(agentId, { "link/secret.txt": "s", "ok.txt": "ok" });
    fake.setOutsideWorkspace(agentId, ["link"]);
    expect(await codeOf(client.files(agentId, { dir: "link" }))).toEqual([400, "outside_workspace"]);
    expect(await codeOf(client.fileContent(agentId, "link/secret.txt"))).toEqual([400, "outside_workspace"]);
    expect((await client.fileContent(agentId, "ok.txt")).size).toBe(2);
  });

  it("refuses a stopped agent (agent_stopped) and an unreporting machine (host_offline)", async () => {
    const { fake, client, agentId } = await setup();
    fake.setFiles(agentId, WORKSPACE);
    fake.setAgentState(agentId, { hostOnline: false });
    expect(await codeOf(client.files(agentId))).toEqual([409, "host_offline"]);
    expect(await codeOf(client.fileContent(agentId, "README.md"))).toEqual([409, "host_offline"]);
    await client.update(agentId, { desired: "stopped" });
    fake.setAgentState(agentId, { hostOnline: true });
    expect(await codeOf(client.files(agentId))).toEqual([409, "agent_stopped"]);
    expect(fake.wakes).toEqual([]);
  });

  it("answers agent_not_found for an unknown agent", async () => {
    const { client } = await setup();
    expect(await codeOf(client.files("no-such-agent"))).toEqual([404, "agent_not_found"]);
  });

  it("keeps the host's transient codes: 429 file_requests_busy, 502 host_refused, 504 host_timeout", async () => {
    const { fake, client, agentId } = await setup();
    fake.setFiles(agentId, WORKSPACE);
    fake.failNext("GET", "/api/cloud-agents/*/files", 429, { error: "Too many file requests are waiting.", code: "file_requests_busy" });
    expect(await codeOf(client.files(agentId))).toEqual([429, "file_requests_busy"]);
    fake.failNext("GET", "/api/cloud-agents/*/files/content", 502, { error: "The machine could not read the file.", code: "host_refused" });
    expect(await codeOf(client.fileContent(agentId, "README.md"))).toEqual([502, "host_refused"]);
    fake.failNext("GET", "/api/cloud-agents/*/files", 504, { error: "The machine did not answer.", code: "host_timeout" });
    const timeout = await refusalOf(client.files(agentId));
    expect([timeout.status, timeout.code, timeout.message]).toEqual([504, "host_timeout", "The machine did not answer."]);
    expect((await client.files(agentId)).entries.length).toBeGreaterThan(0);
  });

  it("a bare 404 (no code) stays distinct from a file's not_found", async () => {
    const { fake, client, agentId } = await setup();
    fake.setFiles(agentId, WORKSPACE);
    fake.failNext("GET", "/api/cloud-agents/*/files", 404, { error: "Not found" });
    expect(await codeOf(client.files(agentId))).toEqual([404, "unavailable"]);
    expect(await codeOf(client.fileContent(agentId, "missing.md"))).toEqual([404, "not_found"]);
  });
});

describe("waking the container", () => {
  it("a file request wakes a stopped container, waits for it, and records the wake once", async () => {
    const { fake, client, agentId } = await setup({ wakeMs: 60 });
    fake.setFiles(agentId, WORKSPACE);
    expect(fake.agents()[0]).toMatchObject({ container: "stopped" });
    const started = Date.now();
    const [first, second] = await Promise.all([client.files(agentId), client.fileContent(agentId, "README.md")]);
    expect(Date.now() - started).toBeGreaterThanOrEqual(50);
    expect(first.entries.length).toBeGreaterThan(0);
    expect(second.name).toBe("README.md");
    expect(fake.wakes.map((wake) => [wake.agentId, wake.reason])).toEqual([[agentId, "files"]]);
    expect(fake.agents()[0]).toMatchObject({ container: "running", process: "idle" });
    await client.files(agentId);
    expect(fake.wakes).toHaveLength(1);
  });

  it("a run records its own wake", async () => {
    const { fake, client, agentId } = await setup();
    await client.startRun(agentId, "hi");
    await new Promise((resolve) => setTimeout(resolve, 5));
    expect(fake.wakes.map((wake) => wake.reason)).toEqual(["run"]);
  });
});

describe("content and download", () => {
  it("uploads a file and downloads it with its size and sha256 verified, without the key", async () => {
    const { fake, client, agentId } = await setup();
    fake.setFiles(agentId, WORKSPACE);
    const before = Date.now();
    const content = await client.fileContent(agentId, "notes/today.md");
    expect(content).toMatchObject({ path: "notes/today.md", name: "today.md", size: 5, contentType: "text/markdown" });
    expect(content.sha256).toBe(createHash("sha256").update("today").digest("hex"));
    expect(content.url.startsWith(`${fake.origin}/storage/`)).toBe(true);
    const expires = Date.parse(content.expiresAt) - before;
    expect(expires).toBeGreaterThan(4 * 60_000);
    expect(expires).toBeLessThanOrEqual(5 * 60_000 + 1000);
    const seen: (string | null)[] = [];
    const bytes = await downloadCloudFile(content, { fetch: async (input, init) => {
      seen.push(new Headers(init?.headers).get("authorization"));
      return globalThis.fetch(input, init);
    } });
    expect(new TextDecoder().decode(bytes)).toBe("today");
    expect(seen).toEqual([null]);
    const raw = await fetch(content.url);
    expect(raw.headers.get("content-type")).toBe("application/octet-stream");
  });

  it("guesses the content type from the extension", async () => {
    const { fake, client, agentId } = await setup();
    fake.setFiles(agentId, { "a.txt": "a", "b.png": new Uint8Array([1, 2]), "c.json": "{}", "d.bin": "d", "Makefile": "all:", "e.MD": "#" });
    const types = await Promise.all(["a.txt", "b.png", "c.json", "d.bin", "Makefile", "e.MD"].map(async (path) => (await client.fileContent(agentId, path)).contentType));
    expect(types).toEqual(["text/plain", "image/png", "application/json", "application/octet-stream", "application/octet-stream", "text/markdown"]);
    const png = await client.fileContent(agentId, "b.png");
    expect([...await downloadCloudFile(png)]).toEqual([1, 2]);
  });

  it("refuses a directory (not_a_file), a missing file (not_found) and an oversized one (too_large)", async () => {
    const { fake, client, agentId } = await setup();
    fake.setFiles(agentId, WORKSPACE);
    expect(await codeOf(client.fileContent(agentId, "notes"))).toEqual([400, "not_a_file"]);
    expect(await codeOf(client.fileContent(agentId, "notes/none.md"))).toEqual([404, "not_found"]);
    fake.setFileSize(agentId, "README.md", 25 * 1024 * 1024 + 1);
    expect(await codeOf(client.fileContent(agentId, "README.md"))).toEqual([413, "too_large"]);
    expect((await client.files(agentId)).entries.find((entry) => entry.path === "README.md")?.size).toBe(25 * 1024 * 1024 + 1);
  });

  it("honours a lower fileMaxBytes", async () => {
    const { fake, client, agentId } = await setup({ fileMaxBytes: 4 });
    fake.setFiles(agentId, { "small.txt": "1234", "big.txt": "12345" });
    expect((await client.fileContent(agentId, "small.txt")).size).toBe(4);
    expect(await codeOf(client.fileContent(agentId, "big.txt"))).toEqual([413, "too_large"]);
  });

  it("refuses a corrupted download as checksum_mismatch; the next download is clean", async () => {
    const { fake, client, agentId } = await setup();
    fake.setFiles(agentId, WORKSPACE);
    const content = await client.fileContent(agentId, "README.md");
    fake.corruptNextDownload(agentId);
    expect(await codeOf(downloadCloudFile(content))).toEqual([0, "checksum_mismatch"]);
    expect(new TextDecoder().decode(await downloadCloudFile(content))).toBe("# Hello\n");
  });

  it("refuses an expired link as link_expired; asking again gives a working one", async () => {
    const { fake, client, agentId } = await setup();
    fake.setFiles(agentId, WORKSPACE);
    const content = await client.fileContent(agentId, "README.md");
    fake.expireLinks();
    expect(await codeOf(downloadCloudFile(content))).toEqual([403, "link_expired"]);
    const fresh = await client.fileContent(agentId, "README.md");
    expect(fresh.url).not.toBe(content.url);
    expect((await downloadCloudFile(fresh)).byteLength).toBe(8);
  });
});

describe("card verification", () => {
  it("reports verificationRequired false by default", async () => {
    const { client } = await setup();
    expect(await client.capabilities()).toMatchObject({ canCreate: true, createBlockedReason: null, verificationRequired: false });
    const raw = await (await fetch(`${fake!.origin}/api/cloud-agents/capabilities`, { headers: { authorization: `Bearer ${KEY}` } })).json() as Record<string, unknown>;
    expect(raw.verificationRequired).toBe(false);
  });

  it("blocks create with 402 verification_required and says so on /capabilities first", async () => {
    const { fake, client } = await setup();
    fake.setCapabilities({ verificationRequired: true });
    expect(await client.capabilities()).toMatchObject({ enabled: true, canCreate: false, createBlockedReason: "verification_required", verificationRequired: true });
    const error = await refusalOf(client.create({ name: "Blocked", model: "claude-fable-5.1" }));
    expect([error.status, error.code, error.message]).toEqual([402, "verification_required", "Verify a card to create cloud agents."]);
    fake.setCapabilities({ verificationRequired: false });
    expect(await client.capabilities()).toMatchObject({ canCreate: true, verificationRequired: false });
    await client.create({ name: "Open", model: "claude-fable-5.1" });
  });

  it("takes the reason as a createBlockedReason option too, and no_host_capacity is 409", async () => {
    await fake?.close();
    fake = await startFakeCloudAgents({ createBlockedReason: "verification_required" });
    const client = new CloudAgentsClient({ origin: fake.origin, apiKey: KEY });
    expect((await client.capabilities()).verificationRequired).toBe(true);
    expect(await codeOf(client.create({ name: "x", model: "claude-fable-5.1" }))).toEqual([402, "verification_required"]);
    fake.setCapabilities({ createBlockedReason: "no_host_capacity" });
    expect(await client.capabilities()).toMatchObject({ verificationRequired: false, createBlockedReason: "no_host_capacity" });
    expect(await codeOf(client.create({ name: "x", model: "claude-fable-5.1" }))).toEqual([409, "no_host_capacity"]);
  });
});
