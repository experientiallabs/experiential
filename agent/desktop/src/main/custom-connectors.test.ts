import { randomUUID } from "node:crypto";
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";
import { closeServers, startServer } from "./connector-fake-server.js";
import { ConnectorFiles } from "./connector-store.js";
import { DesktopConnectors } from "./connectors.js";
import { ToolApprovals } from "./tool-approvals.js";

const fixtureServer = join(import.meta.dirname, "../../tests/fixtures/stdio-mcp-server.mjs");
const stdio = (name: string, env?: Record<string, string>) => ({ name, transport: "stdio" as const, command: process.execPath, args: [fixtureServer], ...(env ? { env } : {}) });
let root = "";
afterEach(async () => {
  await closeServers();
  if (root) await rm(root, { recursive: true, force: true });
});

const encryptionOf = (secrets: Map<string, string>) => ({ available: async () => true, encrypt: async (value: string) => { const key = randomUUID(); secrets.set(key, value); return Buffer.from(key); }, decrypt: async (value: Buffer) => secrets.get(value.toString())! });

async function fixture(callTimeoutMs?: () => number | undefined) {
  root = await mkdtemp(join(tmpdir(), "exp-custom-connector-test-"));
  const secrets = new Map<string, string>();
  const connectors = new DesktopConnectors({
    directory: root, account: async () => "first", clientIds: {}, changed: () => {}, ...(callTimeoutMs ? { callTimeoutMs } : {}),
    encryption: { available: async () => true, encrypt: async value => { const key = randomUUID(); secrets.set(key, value); return Buffer.from(key); }, decrypt: async value => secrets.get(value.toString())! },
    open: async href => {
      const authorize = new URL(href);
      const { code } = await (await fetch(authorize)).json() as { code: string };
      const callback = new URL(authorize.searchParams.get("redirect_uri")!);
      callback.searchParams.set("code", code);
      callback.searchParams.set("state", authorize.searchParams.get("state")!);
      expect((await fetch(callback)).ok).toBe(true);
    },
  });
  return { connectors, secrets };
}

it("adds a command server that turns on once it answers, switches off and on, and keeps a saved secret left blank on edit", async () => {
  const { connectors, secrets } = await fixture();
  const added = await connectors.addCustomServer(stdio("Notes", { FIXTURE_REQUIRE: "NOTES_KEY", NOTES_KEY: "k-123456" }), { enabled: true, test: true });
  expect(added).toMatchObject({ name: "Notes", enabled: true, toolCount: 6, server: { transport: "stdio", envNames: ["FIXTURE_REQUIRE", "NOTES_KEY"] } });
  expect(JSON.stringify(added)).not.toContain("k-123456");
  expect([...secrets.values()].some(value => value.includes("k-123456"))).toBe(true);
  const [session] = await connectors.sessions(await connectors.connectedAccounts(), new AbortController().signal);
  expect(session!.tools).toHaveLength(6);
  await session!.close();

  const off = await connectors.setEnabled(added.id, false);
  expect(off).toMatchObject({ enabled: false, accounts: [] });
  expect(await connectors.connectedAccounts()).toEqual([]);
  expect(await connectors.sessions([{ id: added.id, connectionId: added.connectionId! }], new AbortController().signal)).toEqual([]);
  expect(await connectors.setEnabled(added.id, true)).toMatchObject({ enabled: true });

  const edited = await connectors.updateCustomServer(added.id, { ...stdio("Notes 2", { FIXTURE_REQUIRE: "NOTES_KEY", NOTES_KEY: "" }), timeoutMs: 120_000 });
  expect(edited).toMatchObject({ name: "Notes 2", enabled: true, server: { timeoutMs: 120_000 } });
  await expect(connectors.addCustomServer(stdio("Same"), { enabled: false })).rejects.toThrow("already added");
});

it("saves a server whose test fails as off with the reason, and one added off without testing it", async () => {
  const { connectors } = await fixture();
  const failed = await connectors.addCustomServer(stdio("Mail", { FIXTURE_REQUIRE: "IMAP_PASSWORD" }), { enabled: true, test: true });
  expect(failed).toMatchObject({ enabled: false, offReason: expect.stringContaining("stopped before it answered") });
  const parked = await connectors.addCustomServer({ ...stdio("Parked"), args: [fixtureServer, "--parked"] }, { enabled: false });
  expect(parked).toMatchObject({ enabled: false });
  expect(parked.offReason).toBeUndefined();
  expect(await connectors.connectedAccounts()).toEqual([]);
});

it("names refused keys, lets them be fixed, and reports a server that stops starting", async () => {
  const { connectors } = await fixture();
  const server = await startServer(false, { apiKey: "good-key-1" });
  const refused = await connectors.addCustomServer({ name: "Keys", transport: "http", url: server.base + "/mcp", headers: { "X-Api-Key": "bad-key-1" } }, { enabled: true, test: true });
  expect(refused).toMatchObject({ enabled: false, keysRefused: { status: 401, names: ["X-Api-Key"] } });
  expect(refused.offReason).toContain("didn't accept the keys");
  const fixed = await connectors.updateCustomServer(refused.id, { name: "Keys", transport: "http", url: server.base + "/mcp", headers: { "X-Api-Key": "good-key-1" } });
  expect(fixed).toMatchObject({ enabled: true, toolCount: 2 });
  expect(fixed.keysRefused).toBeUndefined();

  const broken = await connectors.addCustomServer(stdio("Broken", { FIXTURE_REQUIRE: "MISSING" }), { enabled: true });
  expect(broken.enabled).toBe(true);
  await connectors.checkHealth(true);
  expect((await connectors.statuses()).find(row => row.id === broken.id)?.problem).toMatch(/^Doesn't start: .*checked again on its own/);
});

it("holds several accounts of one server under unique labels, with their own tool names, and revokes on sign-out", async () => {
  const { connectors } = await fixture();
  const server = await startServer(true);
  const first = await connectors.addCustomServer({ name: "Tracker", transport: "http", url: server.base + "/mcp" }, { enabled: true, test: true });
  expect(first.enabled).toBe(true);
  await connectors.addAccount(first.id, "Work");
  await expect(connectors.addAccount(first.id, "work")).rejects.toThrow("already called work");
  const row = (await connectors.statuses()).find(item => item.id === first.id)!;
  expect(row.accounts!.map(account => [account.label, account.slot])).toEqual([[first.label, ""], ["Work", "work"]]);
  const sessions = await connectors.sessions(await connectors.connectedAccounts(), new AbortController().signal);
  const names = sessions.flatMap(session => session.tools.map(tool => tool.name));
  expect(names).toContain(`mcp__${first.id.replace("-", "_")}__search_issues`);
  expect(names).toContain(`mcp__${first.id.replace("-", "_")}_work__search_issues`);
  await Promise.all(sessions.map(session => session.close()));

  await connectors.disconnectAccount(first.id, row.accounts![1]!.connectionId);
  expect(server.revoked.length).toBeGreaterThan(0);
  expect((await connectors.statuses()).find(item => item.id === first.id)!.accounts).toHaveLength(1);
});

it("drops retired directory entries on load", async () => {
  const { connectors } = await fixture();
  await mkdir(join(root, "first"), { recursive: true });
  await writeFile(join(root, "first", "retired-app.enc"), "x");
  await connectors.statuses();
  expect(await readdir(join(root, "first"))).not.toContain("retired-app.enc");
});

it("remembers Always allow per conversation until the server's settings change, and removes it on request", async () => {
  root = await mkdtemp(join(tmpdir(), "exp-grants-test-"));
  const file = join(root, "tool-grants.json");
  const approvals = new ToolApprovals(() => {});
  await approvals.persistTo(file, "bot");
  const request = { provider: "custom-0000000000000000", providerName: "Notes", account: "notes", tool: "echo", arguments: {}, connectionId: "c1", configHash: "hash-1" };
  const first = approvals.confirm({ id: "bot-a", title: "Ada" }, request, new AbortController().signal);
  expect(approvals.current()).toMatchObject({ alwaysAllow: "bot" });
  approvals.decide(approvals.current()!.id, "allow-always");
  await expect(first).resolves.toBe(true);

  const reloaded = new ToolApprovals(() => {});
  await new Promise(resolve => setTimeout(resolve, 50));
  await reloaded.persistTo(file, "bot");
  await expect(reloaded.confirm({ id: "bot-a", title: "Ada" }, request, new AbortController().signal)).resolves.toBe(true);
  const other = reloaded.confirm({ id: "bot-b", title: "Bo" }, request, new AbortController().signal);
  expect(reloaded.current("bot-b")).not.toBeNull();
  reloaded.decide(reloaded.current("bot-b")!.id, "deny");
  await expect(other).resolves.toBe(false);
  const changed = reloaded.confirm({ id: "bot-a", title: "Ada" }, { ...request, configHash: "hash-2" }, new AbortController().signal);
  expect(reloaded.current("bot-a")).not.toBeNull();
  reloaded.decide(reloaded.current("bot-a")!.id, "allow-once");
  await changed;
  const [grant] = reloaded.savedGrants({ conversationId: "bot-a" });
  expect(grant).toMatchObject({ provider: "custom-0000000000000000", tool: "echo", providerName: "Notes" });
  await reloaded.removeGrant(grant!.id);
  expect(reloaded.savedGrants()).toEqual([]);
  // A local tool can never be always allowed.
  const local = reloaded.confirm({ id: "bot-a", title: "Ada" }, { provider: "local", account: "/w", tool: "bash", arguments: {} }, new AbortController().signal);
  expect(reloaded.current("bot-a")!.alwaysAllow).toBeUndefined();
  expect(() => reloaded.decide(reloaded.current("bot-a")!.id, "allow-always")).toThrow("only be allowed for this chat");
  reloaded.decide(reloaded.current("bot-a")!.id, "deny");
  await local;
});

it("gives a server without its own call time limit the app's limit, and keeps a server's own (N-614)", async () => {
  const { connectors } = await fixture(() => 10 * 60_000);
  const plain = await connectors.addCustomServer(stdio("Plain"), { enabled: true, test: true });
  const own = await connectors.addCustomServer({ ...stdio("Own"), args: [fixtureServer, "own"], timeoutMs: 2 * 60_000 }, { enabled: true, test: true });
  const limit = async (id: string) => {
    const [session] = await connectors.sessions([{ id, connectionId: (id === plain.id ? plain : own).connectionId! }], new AbortController().signal);
    const values = new Set(session!.tools.map((tool) => tool.timeoutMs));
    await session!.close();
    return values;
  };
  expect(await limit(plain.id)).toEqual(new Set([10 * 60_000]));
  expect(await limit(own.id)).toEqual(new Set([2 * 60_000]));
});

it("records how a server's tools changed and stops honoring grants for a changed tool", async () => {
  const { connectors } = await fixture();
  const approvals = new ToolApprovals(() => {});
  await approvals.persistTo(join(root, "grants.json"), "conversation");
  const confirm = (request: Parameters<ToolApprovals["confirm"]>[1], signal: AbortSignal) => approvals.confirm({ id: "chat", title: "Chat" }, request, signal);
  const added = await connectors.addCustomServer(stdio("Items", { FIXTURE_TOOLS: "2" }), { enabled: true, test: true });
  const open = async () => (await connectors.sessions(await connectors.connectedAccounts(), new AbortController().signal))[0]!;
  let session = await open();
  const item = session.tools.find((tool) => tool.name.endsWith("item_0"))!;
  const first = session.call(item.name, {}, new AbortController().signal, confirm);
  approvals.decide(approvals.current()!.id, "allow-always");
  await first;
  await session.close();
  // Same tools again: the saved grant still covers it.
  session = await open();
  await session.call(item.name, {}, new AbortController().signal, confirm);
  expect(approvals.current()).toBeNull();
  await session.close();
  expect((await connectors.statuses()).find((row) => row.id === added.id)?.toolChanges).toBeUndefined();
  // The server now offers one more tool (only a value changed, so no capability review): the change is recorded.
  await connectors.updateCustomServer(added.id, stdio("Items", { FIXTURE_TOOLS: "3" }));
  session = await open();
  await session.close();
  expect((await connectors.statuses()).find((row) => row.id === added.id)?.toolChanges).toMatchObject({ added: ["item_2"], removed: [], changed: [] });
  // A tool whose description changes is asked again: grants carry each tool's digest.
  const { toolDigest } = await import("./connector-session.js");
  expect(toolDigest({ description: "a", schema: {} })).not.toBe(toolDigest({ description: "b", schema: {} }));
  expect(toolDigest({ description: "a", schema: { type: "object" } })).not.toBe(toolDigest({ description: "a", schema: {} }));
});

it("keeps an edited server off, without running it, when the edit changes what it runs, reaches or receives", async () => {
  const { connectors } = await fixture();
  const added = await connectors.addCustomServer(stdio("Notes"), { enabled: true, test: true });
  await connectors.setOptions(added.id, { readOnly: true });
  const ran = join(root, "ran.txt");
  // The new command would leave a file behind if it ran.
  const changed = await connectors.updateCustomServer(added.id, { name: "Notes", transport: "stdio", command: process.execPath,
    args: ["-e", `require("fs").writeFileSync(${JSON.stringify(ran)}, "ran")`], env: { NEW_TOKEN: "secret-value" } });
  expect(changed.enabled).toBe(false);
  expect(changed.capabilityChange).toEqual([
    { kind: "command", before: `${process.execPath} ${fixtureServer}`, after: `${process.execPath} -e require("fs").writeFileSync(${JSON.stringify(ran)}, "ran")` },
    { kind: "env", added: ["NEW_TOKEN"], removed: [] },
  ]);
  expect(changed.readOnlyByUser).toBeUndefined();
  expect(JSON.stringify(changed)).not.toContain("secret-value");
  await new Promise((done) => setTimeout(done, 300));
  await expect(readdir(root)).resolves.not.toContain("ran.txt");
  expect(await connectors.connectedAccounts()).toEqual([]);
  // Changing it back to the reviewed shape is not a change; a capability-free edit tests and turns it on.
  const restored = await connectors.updateCustomServer(added.id, stdio("Notes"));
  expect(restored.capabilityChange).toBeUndefined();
  expect(restored.enabled).toBe(true);
});

it("keeps every connector's cached facts when several are recorded at once", async () => {
  const { connectors } = await fixture();
  await mkdir(join(root, "first"), { recursive: true });
  // Health checks and opening sessions record tool counts concurrently through this one writer.
  const note = (connectors as unknown as { noteTools(account: string, id: string, update: { toolCount: number }): Promise<void> }).noteTools.bind(connectors);
  const ids = Array.from({ length: 8 }, (_, n) => `custom-${String(n).padStart(16, "0")}`);
  await Promise.all(ids.map((id, n) => note("first", id, { toolCount: n + 1 })));
  const cache = JSON.parse(await readFile(join(root, "first", "connector-cache.json"), "utf8")) as Record<string, { toolCount?: number }>;
  expect(ids.map(id => cache[id]?.toolCount)).toEqual(ids.map((_, n) => n + 1));
});

it("signing one account out ends that account's chat sessions and keeps the others running", async () => {
  const { connectors } = await fixture();
  const server = await startServer(true);
  const first = await connectors.addCustomServer({ name: "Tracker", transport: "http", url: server.base + "/mcp" }, { enabled: true, test: true });
  await connectors.addAccount(first.id, "Work");
  const work = (await connectors.statuses()).find(item => item.id === first.id)!.accounts![1]!;
  const sessions = await connectors.sessions(await connectors.connectedAccounts(), new AbortController().signal);
  const tool = (namespace: string) => `mcp__${namespace.replaceAll("-", "_")}__search_issues`;
  const primary = sessions.find(session => session.tools.some(item => item.name === tool(first.id)))!;
  const added = sessions.find(session => session.tools.some(item => item.name === tool(`${first.id}-work`)))!;
  await connectors.disconnectAccount(first.id, work.connectionId);
  const allow = async () => true;
  await expect(primary.call(tool(first.id), { query: "x" }, new AbortController().signal, allow)).resolves.toBeTruthy();
  await expect(added.call(tool(`${first.id}-work`), { query: "x" }, new AbortController().signal, allow)).rejects.toThrow();
  await Promise.all(sessions.map(session => session.close()));
});

it("reconnects the signed-out account the person chose and leaves the first account as it was", async () => {
  const { connectors, secrets } = await fixture();
  const server = await startServer(true);
  const first = await connectors.addCustomServer({ name: "Tracker", transport: "http", url: server.base + "/mcp" }, { enabled: true, test: true });
  await connectors.addAccount(first.id, "Work");
  // The added account's server asked it to sign in again.
  const files = new ConnectorFiles(root, encryptionOf(secrets));
  const saved = (await files.read("first", first.id, "work"))!.remote!;
  await files.write("first", first.id, "work", { ...saved, signedOut: true });
  const before = (await connectors.statuses()).find(item => item.id === first.id)!.accounts!;
  expect(before.map(account => [account.label, Boolean(account.signedOut)])).toEqual([[first.label, false], ["Work", true]]);
  const registrations = server.registrations.length;
  await connectors.reconnectAccount(first.id, before[1]!.connectionId);
  expect(server.registrations.length).toBe(registrations + 1);
  const after = (await connectors.statuses()).find(item => item.id === first.id)!.accounts!;
  expect(after.map(account => [account.label, account.slot, Boolean(account.signedOut)])).toEqual([[first.label, "", false], ["Work", "work", false]]);
  expect(after[0]!.connectionId).toBe(before[0]!.connectionId);
  await expect(connectors.reconnectAccount(first.id, "gone")).rejects.toThrow("already signed out");
});

it("signs in to an OAuth server that also takes a routing header, and treats a key header as the server's sign-in", async () => {
  const { connectors } = await fixture();
  const server = await startServer(true);
  const routed = await connectors.addCustomServer({ name: "Tenant", transport: "http", url: server.base + "/mcp", headers: { "X-Tenant-ID": "acme" } }, { enabled: true, test: true });
  expect(routed).toMatchObject({ enabled: true, toolCount: 2, server: { signsIn: true } });
  expect(routed.keysRefused).toBeUndefined();
  expect(server.registrations).toHaveLength(1);
  const keyed = await connectors.addCustomServer({ name: "Keyed", transport: "http", url: server.base + "/mcp?keyed", headers: { Authorization: "Bearer wrong-key-1" } }, { enabled: true, test: true });
  expect(keyed).toMatchObject({ enabled: false, keysRefused: { status: 401, names: ["Authorization"] } });
  expect(server.registrations).toHaveLength(1);
});

it("checks a bot-added server's address on every connect: a name that now points into a private network is refused (GP-42)", async () => {
  const { connectors } = await fixture();
  let address = "93.184.216.34";
  (connectors as unknown as { options: { lookup: unknown } }).options.lookup = async () => [{ address, family: 4 }];
  const added = await connectors.addCustomServer({ name: "Docs", transport: "http", url: "https://mcp.docs.example/mcp" }, { enabled: false, addedBy: "bot" });
  // Between the bot adding it and the first connect, the name moves into the network.
  address = "10.0.0.7";
  const tested = await connectors.test(added.id);
  expect(tested.enabled).toBe(false);
  expect(tested.offReason).toContain("public https address");
  // A server the person added is never held to it.
  const own = await connectors.addCustomServer({ name: "Mine", transport: "http", url: "https://mcp.mine.example/mcp" }, { enabled: false });
  expect((await connectors.test(own.id)).offReason ?? "").not.toContain("public https address");
});
