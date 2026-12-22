import { execFile, spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { appendFile, mkdir, mkdtemp, open, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { build } from "esbuild";
import { promisify } from "node:util";
import { PLATFORM_TOOL_NAMES, TRACES_SKILL_NAME } from "../../../src/platform/index.js";
import { startFakeGateway, type FakeGateway } from "../../../src/testing/fake-gateway.js";
import type { DesktopEvent } from "../shared.js";
import { DesktopService, runLimit, runnerEnvironment } from "./service.js";
import { HostBrowserAccess } from "./host-browser-access.js";
import { ConversationStore } from "./storage.js";
import { runEnding, runnerAlive } from "./recovery.js";
import { toolSession } from "./crew-features/host.js";
import { hello } from "./crew-features/hello.fixture.js";

let service: DesktopService | undefined;
let gateway: FakeGateway | undefined;
let root: string | undefined;
afterEach(async () => { await service?.close(); await gateway?.close(); if (root) await rm(root, { recursive: true, force: true }); });
async function setup(makeBrowser?: (root: string) => HostBrowserAccess, extraEnv: NodeJS.ProcessEnv = {}) {
  root = await mkdtemp(join(tmpdir(), "exp-desktop-service-"));
  gateway = await startFakeGateway();
  const events: DesktopEvent[] = [];
  const env: NodeJS.ProcessEnv = { PATH: process.env.PATH, HOME: root, EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl, ...extraEnv };
  const credentials = { hostedKey: "xpl_desktop_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" };
  const browser = makeBrowser?.(root);
  service = new DesktopService(new ConversationStore(join(root, "conversations"), root), resolve("dist/runtime/desktop-runner.mjs"), env, (event) => events.push(event), async () => credentials, process.execPath, browser);
  await service.initialize();
  const conversation = await service.store.create(root);
  return { service, gateway, events, conversation, env, root, credentials, browser };
}
async function pendingTool(service: DesktopService, name: string) {
  await expect.poll(() => service.approvals.current()?.tool, { timeout: 12_000 }).toBe(name);
  return service.approvals.current()!;
}
function advertisedPlatformTools(completion: Record<string, unknown>) {
  const tools = completion.tools as { function: { name: string } }[];
  return tools.map((tool) => tool.function.name).filter((name) => name.startsWith("experiential_")).sort();
}
it("offers the CLI's platform tools and waits for approval before reading with the signed-in account", async () => {
  const { service, gateway, conversation, credentials } = await setup();
  const detail = "/api/orgs/first/usage/requests/req-1";
  gateway.setRead("/api/whoami", { org_id: "first" });
  gateway.setRead(detail, { request_id: "req-1", model: "fake-model", status: "failed", error_message: "fixture timeout", body: null });
  gateway.setRead(`${detail}/attempts`, { attempts: [] });
  gateway.setRead("/api/orgs/first/telemetry-settings", { capture_prompt_content: false });
  gateway.script([{ calls: [{ name: "experiential_get_request", arguments: { request_id: "req-1" } }] }, { text: "The request timed out." }]);
  await service.send(conversation.id, "Why did req-1 fail?", "fake-model");
  const review = await pendingTool(service, "experiential_get_request");
  expect(review.provider).toBe("local");
  expect(gateway.requests.some((request) => request.path === detail)).toBe(false);
  service.approvals.decide(review.id, "allow-once");
  await expect.poll(() => service.activeState(), { timeout: 20_000 }).toEqual([]);

  const [first, reply] = gateway.completions();
  expect(advertisedPlatformTools(first!)).toEqual([...PLATFORM_TOOL_NAMES].sort());
  expect(JSON.stringify(first?.messages)).toContain(TRACES_SKILL_NAME);
  expect(gateway.requests.find((request) => request.path === detail)).toMatchObject({
    method: "GET", headers: { authorization: `Bearer ${credentials.hostedKey}` },
  });
  const messages = JSON.stringify(reply?.messages);
  expect(messages).toContain("fixture timeout");
  expect(messages).toContain("prompt capture is off");
  expect(messages).not.toContain(credentials.hostedKey);
});
it("omits the platform tools and traces skill when desktop starts with the CLI opt-out", async () => {
  const { service, gateway, conversation, env } = await setup();
  env.EXP_CODE_PLATFORM_TOOLS = "0";
  gateway.script([{ text: "Hello." }]);
  await service.send(conversation.id, "Hello", "fake-model");
  await expect.poll(() => service.activeState(), { timeout: 20_000 }).toEqual([]);
  const [first] = gateway.completions();
  expect(advertisedPlatformTools(first!)).toEqual([]);
  expect(JSON.stringify(first?.messages)).not.toContain(TRACES_SKILL_NAME);
  expect(gateway.requests.filter((request) => request.path.startsWith("/api/"))).toEqual([]);
});
it("routes the bundled agent's browser requests through desktop consent and hides the tool when disabled", async () => {
  const approve = vi.fn(async () => true);
  const act = vi.fn(async () => "Fixture page from the shared browser");
  const context = await setup((dir) => new HostBrowserAccess(join(dir, "browser.json"), approve, async () => ({ act, disconnect: async () => {} }), () => {}));
  await context.browser!.setting(true);
  context.gateway.script([{ calls: [{ name: "host_browser", arguments: { action: "new_tab", url: "https://example.org/" } }] }, { text: "Found it." }]);
  await context.service.send(context.conversation.id, "Open the guide in a new Chrome tab", "fake-model");
  const first = await pendingTool(context.service, "host_browser");
  expect(approve).not.toHaveBeenCalled();
  expect(act).not.toHaveBeenCalled();
  context.service.approvals.decide(first.id, "allow-once");
  await expect.poll(() => context.service.activeState(), { timeout: 20_000 }).toEqual([]);
  expect(approve).toHaveBeenCalledTimes(1);
  expect(act).toHaveBeenCalledTimes(1);
  expect(JSON.stringify(context.gateway.completions().at(-1))).toContain("Fixture page from the shared browser");
  context.gateway.script([{ calls: [{ name: "host_browser", arguments: { action: "list_tabs" } }] }, { text: "Done" }]);
  await context.service.send(context.conversation.id, "List the tabs", "fake-model");
  context.service.approvals.decide((await pendingTool(context.service, "host_browser")).id, "deny");
  await expect.poll(() => context.service.activeState(), { timeout: 20_000 }).toEqual([]);
  expect(act).toHaveBeenCalledTimes(1);
  await context.browser!.setting(false);
  context.gateway.script([{ text: "Done" }]);
  await context.service.send(context.conversation.id, "Continue", "fake-model");
  await expect.poll(() => context.service.activeState(), { timeout: 20_000 }).toEqual([]);
  expect(JSON.stringify(context.gateway.completions().at(-1)?.tools)).not.toContain("host_browser");
});
it("completes a single local message past 60 tool turns", async () => {
  const { service, gateway, conversation, root } = await setup();
  await writeFile(join(root, "example.txt"), "local file");
  const read = { calls: [{ name: "read", arguments: { path: "example.txt" } }] };
  gateway.script([...Array.from({ length: 60 }, () => read), { text: "Finished." }]);
  const chat = await service.send(conversation.id, "Read the file until finished.", "fake-model");
  const runDir = service.store.runDirectory(chat.id, chat.runs[0]!);
  const spec = JSON.parse(await readFile(join(runDir, "run.json"), "utf8"));
  expect(spec).not.toHaveProperty("deadline");
  expect(spec).not.toHaveProperty("maxTurns");
  service.approvals.decide((await pendingTool(service, "read")).id, "allow-chat");
  await expect.poll(() => service.activeState(), { timeout: 20_000 }).toEqual([]);
  const [run] = await service.store.history(chat.id);
  expect(run?.events.at(-1)).toMatchObject({ type: "run_end", status: "complete", turns: 61 });
});
it("runs the real bundled agent, writes a local file, and resumes its saved context", async () => {
  const context = await setup();
  context.gateway.script([{ calls: [{ name: "write", arguments: { path: "result.txt", content: "desktop works" } }] }, { text: "Created result.txt" }]);
  await context.service.send(context.conversation.id, "Write a result file", "fake-model");
  const review = await pendingTool(context.service, "write");
  expect(review).toMatchObject({ provider: "local", account: context.conversation.workspace, arguments: { path: "result.txt", content: "desktop works" } });
  await expect(readFile(join(context.root, "result.txt"))).rejects.toMatchObject({ code: "ENOENT" });
  context.service.approvals.decide(review.id, "allow-chat");
  await expect.poll(() => context.service.activeState(), { timeout: 20_000 }).toEqual([]);
  expect(await readFile(join(context.root, "result.txt"), "utf8")).toBe("desktop works");
  expect(context.events.some((event) => event.type === "events" && event.events.some((item) => item.type === "tool_end"))).toBe(true);
  const history = await context.service.store.history(context.conversation.id);
  expect(history[0]?.events.some((event) => event.type === "run_end" && event.status === "complete")).toBe(true);
  context.gateway.script([{ calls: [{ name: "write", arguments: { path: "second.txt", content: "updated" } }] }, { text: "I remember the file." }]);
  await context.service.send(context.conversation.id, "What did you create?", "fake-model");
  await expect.poll(() => context.service.activeState(), { timeout: 20_000 }).toEqual([]);
  expect(JSON.stringify(context.gateway.completions().at(-1))).toContain("Write a result file");
  expect(await readFile(join(context.root, "second.txt"), "utf8")).toBe("updated");
  await context.service.close();
  service = new DesktopService(new ConversationStore(context.service.store.root), resolve("dist/runtime/desktop-runner.mjs"), context.env, () => {}, async () => context.credentials);
  await service.initialize();
  expect((await service.store.history(context.conversation.id)).length).toBe(2);
  context.gateway.script([{ calls: [{ name: "write", arguments: { path: "second.txt", content: "after restart" } }] }, { text: "Done" }]);
  await service.send(context.conversation.id, "Update result after restart", "fake-model");
  service.approvals.decide((await pendingTool(service, "write")).id, "deny");
  await expect.poll(() => service!.activeState(), { timeout: 12_000 }).toEqual([]);
  expect(await readFile(join(context.root, "second.txt"), "utf8")).toBe("updated");
});
it("blocks a denied local read, asks again on retry, and starts fresh in a fork or new chat in the same folder", async () => {
  const { service, gateway, conversation, root } = await setup();
  await writeFile(join(root, "notes.txt"), "local-read-receipt");
  const args = { path: "notes.txt" };
  async function readIn(chatId: string, allow: boolean) {
    gateway.script([{ calls: [{ name: "read", arguments: args }] }, { text: "Done" }]);
    await service.send(chatId, "Read notes", "fake-model");
    const review = await pendingTool(service, "read");
    expect(review.arguments).toEqual(args);
    service.approvals.decide(review.id, allow ? "allow-chat" : "deny");
    await expect.poll(() => service.activeState(), { timeout: 12_000 }).toEqual([]);
    const messages = gateway.completions().at(-1)?.messages as { role: string; content: unknown }[];
    const response = JSON.stringify(messages.findLast(message => message.role === "tool")?.content);
    expect(response).toContain(allow ? "local-read-receipt" : "declined");
  }
  await readIn(conversation.id, false);
  await readIn(conversation.id, true);
  const fork = await service.changeConversation(conversation.id, "fork");
  await readIn(fork.id, false);
  const other = await service.store.newConversation(conversation.workspace);
  await readIn(other.id, false);
});
it("launches the selected native skill in the existing session and keeps its scope", async () => {
  const { service, conversation, gateway: fake } = await setup();
  const id = conversation.id;
  const name = "handoff";
  const draft = { name, description: "Summarize the conversation.", instructions: "Use the chat-specific heading Daybook." };
  await service.skills.save(id, "chat", draft, true);
  await service.skills.save(id, "app", { ...draft, instructions: "Use the application-wide heading Ship log." }, true);
  fake.script([{ text: "The agreed milestone is Tuesday." }]);
  await service.send(id, "The milestone is Tuesday.", "fake-model");
  await expect.poll(() => service.activeState(), { timeout: 20_000 }).toEqual([]);
  fake.script([{ text: "Ship log for Tuesday." }]);
  await service.send(id, "Include the milestone", "fake-model", { scope: "app", name });
  await expect.poll(() => service.activeState(), { timeout: 20_000 }).toEqual([]);
  const sent = JSON.stringify(fake.completions().at(-1));
  expect(sent).toContain("The milestone is Tuesday.");
  expect(sent).toContain("Use the application-wide heading Ship log.");
  expect(sent).toContain("Include the milestone");
  expect(sent).not.toContain("Use the chat-specific heading Daybook.");
  const history = await service.store.history(id);
  expect(history).toHaveLength(2);
  expect(history[1]?.events).toContainEqual(expect.objectContaining({ type: "run_start", prompt: "/skill:handoff Include the milestone" }));
  await expect(service.send(id, "", "fake-model", { scope: "chat", name: "missing" })).rejects.toThrow("no longer exists");
  expect(conversation.runs).toHaveLength(2);
  await service.store.openProject(conversation.workspace);
  fake.script([{ text: "A fresh project handoff." }]);
  const projectChat = await service.send({ project: conversation.workspace }, "", "fake-model", { scope: "app", name });
  await expect.poll(() => service.activeState(), { timeout: 20_000 }).toEqual([]);
  expect(projectChat.workspace).toBe(conversation.workspace);
  expect(projectChat.id).not.toBe(id);
  expect(JSON.stringify(fake.completions().at(-1))).toContain("Use the application-wide heading Ship log.");
  expect(JSON.stringify(fake.completions().at(-1))).not.toContain("The milestone is Tuesday.");
});
it("creates a conversation only on its first accepted prompt, one per new chat even when they start together", async () => {
  const context = await setup();
  const target = { project: context.conversation.workspace };
  const baseline = await readdir(context.service.store.root);
  await expect(context.service.send(target, " ", "fake-model")).rejects.toThrow("Message");
  await expect(context.service.send(target, "Try this", "unknown-model")).rejects.toThrow("unavailable");
  await expect(context.service.send({ project: join(context.root, "unknown") }, "Try this", "fake-model")).rejects.toThrow("Open this project");
  expect(await readdir(context.service.store.root)).toEqual(baseline);
  expect(context.service.store.savedConversations).toEqual([]);
  context.gateway.script([{ text: "One." }, { text: "Two." }]);
  const [thread, other] = await Promise.all([context.service.send(target, "My first message", "fake-model"), context.service.send(target, "Another chat", "fake-model")]);
  expect(thread.title).toBe("My first message");
  expect(thread.workspace).toBe(target.project);
  expect(thread.runs).toHaveLength(1);
  expect(other.id).not.toBe(thread.id);
  expect(context.service.store.savedConversations.map((item) => item.id).sort()).toEqual([thread.id, other.id].sort());
  await expect.poll(() => context.service.activeState(), { timeout: 20_000 }).toEqual([]);
});
it("cleans up a new chat when its first turn cannot start", async () => {
  const context = await setup();
  const original = context.service.store.conversations.map((thread) => thread.id);
  const baseline = await readdir(context.service.store.root);
  const workingDirectory = context.service.store.workingDirectory.bind(context.service.store);
  let scratch: string | undefined;
  vi.spyOn(context.service.store, "workingDirectory").mockImplementationOnce(async (id) => {
    scratch = await workingDirectory(id);
    throw new Error("Unable to start the turn");
  });
  await expect(context.service.send({ project: null }, "First message", "fake-model")).rejects.toThrow("Unable to start");
  expect(context.service.store.conversations.map((thread) => thread.id)).toEqual(original);
  expect(await readdir(context.service.store.root)).toEqual(baseline);
  await expect(readdir(scratch!)).rejects.toMatchObject({ code: "ENOENT" });
});
it("refuses overlapping sends and cancels a real running tool", async () => {
  const context = await setup();
  context.gateway.script([{ calls: [{ name: "bash", arguments: { command: "sleep 30", timeout: 40 } }] }]);
  const first = context.service.send(context.conversation.id, "Wait", "fake-model");
  await expect(context.service.changeConversation(context.conversation.id, "fork")).rejects.toThrow("current action");
  await expect(context.service.send(context.conversation.id, "Overlap", "fake-model")).rejects.toThrow("already working");
  await first;
  context.service.approvals.decide((await pendingTool(context.service, "bash")).id, "allow-chat");
  await expect.poll(() => context.events.some((event) => event.type === "events" && event.events.some((item) => item.type === "tool_start")), { timeout: 15_000 }).toBe(true);
  await context.service.stop();
  await expect.poll(() => context.service.activeState(), { timeout: 15_000 }).toEqual([]);
  expect((await context.service.store.history(context.conversation.id))[0]?.events.some((event) => event.type === "run_end" && event.status === "aborted")).toBe(true);
});
it("dismisses a pending local command on Stop and requires a new approval next turn", async () => {
  const { service, gateway, conversation, root } = await setup();
  const write = { name: "bash", arguments: { command: "touch after-approval.txt" } };
  gateway.script([{ calls: [write] }, { text: "Done" }]);
  await service.send(conversation.id, "Write a marker", "fake-model");
  const first = await pendingTool(service, "bash");
  await service.stop();
  await expect.poll(() => service.activeState(), { timeout: 12_000 }).toEqual([]);
  expect(() => service.approvals.decide(first.id, "allow-chat")).toThrow("no longer active");
  await expect(readFile(join(root, "after-approval.txt"))).rejects.toMatchObject({ code: "ENOENT" });
  gateway.script([{ calls: [write] }, { text: "Done" }]);
  await service.send(conversation.id, "Try again", "fake-model");
  service.approvals.decide((await pendingTool(service, "bash")).id, "allow-chat");
  await expect.poll(() => service.activeState(), { timeout: 12_000 }).toEqual([]);
  expect(await readFile(join(root, "after-approval.txt"), "utf8")).toBe("");
});
it("continues from the forked model transcript and keeps subsequent turns private to each branch", async () => {
  const { service, gateway, conversation } = await setup();
  async function turn(id: string, prompt: string, reply: string) {
    gateway.script([{ text: reply }]);
    await service.send(id, prompt, "fake-model");
    await expect.poll(() => service.activeState(), { timeout: 20_000 }).toEqual([]);
    return JSON.stringify(gateway.completions().at(-1));
  }
  await turn(conversation.id, "Remember the cedar notebook", "The notebook is cedar.");
  const fork = await service.changeConversation(conversation.id, "fork");
  expect(fork.workspace).toBe(conversation.workspace);
  expect(await service.store.history(fork.id)).toEqual(await service.store.history(conversation.id));
  const branched = await turn(fork.id, "Fork-only decision: use blue ink", "Blue ink.");
  expect(branched).toContain("Remember the cedar notebook");
  expect(branched).toContain("The notebook is cedar.");
  const original = await turn(conversation.id, "Original-only decision: green ink", "Green ink.");
  expect(original).not.toContain("Fork-only decision");
  await service.changeConversation(conversation.id, "delete");
  const continued = await turn(fork.id, "Which ink did we choose?", "Blue.");
  expect(continued).toContain("Fork-only decision");
  expect(continued).not.toContain("Original-only decision");
});
it("passes only the required credential and ordinary environment to the runner", () => {
  expect(runnerEnvironment({ PATH: "/bin", HOME: "/tmp/user", AWS_SECRET_ACCESS_KEY: "private", EXP_API_KEY: "old", NODE_OPTIONS: "--require malicious.js" }, "runtime-key")).toEqual({ PATH: "/bin", HOME: "/tmp/user", ELECTRON_RUN_AS_NODE: "1", AGENT_GATEWAY_KEY: "runtime-key", DO_NOT_TRACK: "1" });
});
it("does not launch a runner when the app closes during startup", async () => {
  const context = await setup();
  let entered!: () => void; let release!: () => void;
  const saving = new Promise<void>((resolve) => { entered = resolve; });
  const paused = new Promise<void>((resolve) => { release = resolve; });
  const save = context.service.store.save.bind(context.service.store);
  vi.spyOn(context.service.store, "save").mockImplementationOnce(async () => { await save(); entered(); await paused; });
  const rejected = expect(context.service.send(context.conversation.id, "Never run this", "fake-model")).rejects.toThrow("closing");
  await saving;
  const closed = context.service.close();
  release();
  await Promise.all([closed, rejected]);
  expect(context.service.activeState()).toEqual([]);
  expect(context.gateway.completions()).toHaveLength(0);
  expect(context.conversation.runs).toEqual([]);
  expect(context.conversation.title).toBe("New conversation");
  const reopened = new ConversationStore(context.service.store.root); await reopened.load();
  expect(reopened.get(context.conversation.id).runs).toEqual([]);
  expect(await readdir(join(context.service.store.directory(context.conversation.id), "runs"))).toEqual([]);
});
it("removes an unstarted run after its index save fails", async () => {
  const context = await setup();
  vi.spyOn(context.service.store, "save").mockRejectedValueOnce(new Error("Index write failed"));
  await expect(context.service.send(context.conversation.id, "Never run this", "fake-model")).rejects.toThrow("Index write failed");
  expect(context.service.isBusy()).toBe(false);
  expect(context.conversation.runs).toEqual([]);
  expect(context.conversation.title).toBe("New conversation");
  const reopened = new ConversationStore(context.service.store.root); await reopened.load();
  expect(reopened.get(context.conversation.id).runs).toEqual([]);
  expect(await readdir(join(context.service.store.directory(context.conversation.id), "runs"))).toEqual([]);
});
it("opens conversations even when an old turn is too large to display", async () => {
  const context = await setup(); const runId = randomUUID();
  const directory = context.service.store.runDirectory(context.conversation.id, runId);
  await mkdir(directory, { recursive: true });
  const file = await open(join(directory, "events.jsonl"), "w"); await file.truncate(33 * 1024 * 1024); await file.close();
  await appendFile(join(directory, "events.jsonl"), `\n${JSON.stringify({ seq: 75, ts: 1, type: "text", delta: "unfinished" })}\n`);
  context.conversation.runs.push(runId); await context.service.store.save();
  await context.service.initialize();
  expect(await runEnding(directory)).toEqual({ ended: true, lastSeq: 76 });
  expect((await context.service.store.history(context.conversation.id))[0]?.loadError).toContain("too large");
  expect(await context.service.store.create(context.root)).toBeDefined();
});
it("stops the runner and its shell tools after its host is forcibly killed", async () => {
  const context = await setup();
  const compiled = await build({ stdin: { resolveDir: process.cwd(), contents: `
    import { DesktopService } from "./src/main/service.ts";
    import { ConversationStore } from "./src/main/storage.ts";
    process.once("message", async (config) => {
      try {
        const service = new DesktopService(new ConversationStore(config.store), config.runner, config.env, (event) => {
          process.send(event);
          const review = event.type === "tool-review" && service.approvals.current();
          if (review?.tool === "bash") service.approvals.decide(review.id, "allow-chat");
        }, async () => config.credentials);
        await service.initialize();
        await service.send(config.id, "Wait for a while", "fake-model");
      } catch (error) { process.send({ type: "error", message: error.message }); }
    });
  ` }, bundle: true, platform: "node", format: "cjs", write: false });
  const fixture = join(context.root, "host.cjs"); await writeFile(fixture, compiled.outputFiles[0]!.text);
  const host = spawn(process.execPath, [fixture], { stdio: ["ignore", "ignore", "ignore", "ipc"] });
  const messages: DesktopEvent[] = []; host.on("message", (message) => messages.push(message as DesktopEvent));
  const stopped = new Promise<void>((resolve) => host.once("exit", () => resolve()));
  try {
    context.gateway.script([{ calls: [{ name: "bash", arguments: { command: "echo $$ > shell.pid; sleep 30 & echo $! > sleep.pid; wait; echo unexpected > escaped.txt", timeout: 40 } }] }]);
    host.send({ store: context.service.store.root, runner: resolve("dist/runtime/desktop-runner.mjs"), env: context.env, id: context.conversation.id, credentials: context.credentials });
    await expect.poll(async () => readFile(join(context.root, "sleep.pid"), "utf8").catch(() => ""), { timeout: 15_000 }).not.toBe("");
    const runId = messages.flatMap((event) => event.type === "state" ? event.active.map((run) => run.runId) : [])[0]!;
    const directory = context.service.store.runDirectory(context.conversation.id, runId);
    expect(await runnerAlive(directory, runId)).toBe(true);
    const pids = await Promise.all(["shell.pid", "sleep.pid"].map(async (name) => (await readFile(join(context.root, name), "utf8")).trim()));
    host.kill("SIGKILL"); await stopped;
    // Recovery must wait for the prior writer before making the saved session available again.
    await context.service.initialize();
    expect(await runnerAlive(directory, runId)).toBe(false);
    await expect.poll(async () => Promise.all(pids.map(async (pid) => {
      try { const { stdout } = await promisify(execFile)("/bin/ps", ["-p", pid, "-o", "stat="]); return stdout.trim() !== "" && !stdout.trimStart().startsWith("Z"); }
      catch (error) { if ((error as { code?: unknown }).code === 1) return false; throw error; }
    })), { timeout: 5000 }).toEqual([false, false]);
    expect(await readFile(join(context.root, "escaped.txt"), "utf8").catch(() => null)).toBeNull();
    context.gateway.script([{ text: "Resumed safely." }]);
    await context.service.send(context.conversation.id, "Continue after the interruption", "fake-model");
    await expect.poll(() => context.service.activeState(), { timeout: 15_000 }).toEqual([]);
    expect(JSON.stringify(context.gateway.completions().at(-1))).toContain("Wait for a while");
  } finally { host.kill("SIGKILL"); await stopped; }
});
it("runs two conversations at once, each waiting on its own approval, and stops one without the other", async () => {
  const { service, gateway, conversation, events } = await setup();
  const second = await service.store.create();
  const write = (content: string) => ({ calls: [{ name: "write", arguments: { path: "note.txt", content } }] });
  gateway.script([write("same"), write("same"), { text: "Done." }, { text: "Done." }]);
  await Promise.all([service.send(conversation.id, "Write a note", "fake-model"), service.send(second.id, "Write a note", "fake-model")]);
  await expect(service.send(second.id, "Again", "fake-model")).rejects.toThrow("already working");
  await expect.poll(() => service.approvals.list().map((review) => review.conversationId).sort(), { timeout: 15_000 }).toEqual([conversation.id, second.id].sort());
  expect(service.activeState().map((run) => run.conversationId).sort()).toEqual([conversation.id, second.id].sort());
  expect(events.some((event) => event.type === "state" && event.active.length === 2)).toBe(true);
  // Deciding the second conversation's request first leaves the first one waiting.
  service.approvals.decide(service.approvals.current(second.id)!.id, "allow-once");
  await expect.poll(() => service.activeState().map((run) => run.conversationId), { timeout: 20_000 }).toEqual([conversation.id]);
  expect(service.approvals.current(conversation.id)?.tool).toBe("write");
  await service.stop(conversation.id);
  await expect.poll(() => service.activeState(), { timeout: 15_000 }).toEqual([]);
  expect((await service.store.history(second.id))[0]?.events.at(-1)).toMatchObject({ type: "run_end", status: "complete" });
  expect((await service.store.history(conversation.id))[0]?.events.at(-1)).toMatchObject({ type: "run_end", status: "aborted" });
});
it("queues a start past the run limit, reports it, and starts it when a slot frees", async () => {
  const { service, gateway, conversation, events } = await setup(undefined, { EXP_CODE_DESKTOP_MAX_RUNS: "1" });
  const second = await service.store.create(), third = await service.store.create();
  gateway.script([{ calls: [{ name: "write", arguments: { path: "a.txt", content: "a" } }] }, { text: "First done." }, { text: "Second done." }]);
  await service.send(conversation.id, "Write a", "fake-model");
  const queued = service.send(second.id, "Then this", "fake-model");
  const withdrawn = service.send(third.id, "And this", "fake-model");
  await expect.poll(() => service.slots().queued.map((entry) => entry.conversationId)).toEqual([second.id, third.id]);
  expect(service.isWorking(second.id)).toBe(true);
  expect(events.some((event) => event.type === "state" && event.queued.length === 2 && event.limit === 1)).toBe(true);
  await service.stop(third.id);
  await expect(withdrawn).rejects.toThrow("Stopped before it started.");
  service.approvals.decide((await pendingTool(service, "write")).id, "allow-once");
  await queued;
  await expect.poll(() => service.activeState(), { timeout: 20_000 }).toEqual([]);
  expect(service.slots().queued).toEqual([]);
  expect((await service.store.history(second.id))[0]?.events.some((event) => event.type === "text" && event.delta.includes("Second done."))).toBe(true);
  expect(third.runs).toEqual([]);
  expect(() => runLimit({ EXP_CODE_DESKTOP_MAX_RUNS: "0" })).toThrow(/1 to 32/);
  expect(runLimit({})).toBe(6);
});
it("serves a Crew feature's tool to the bundled agent over the run's host pipe", async () => {
  const { service, gateway, conversation } = await setup();
  const plan = { chat: { kind: "bot" as const, id: randomUUID() }, conversationId: conversation.id, prompt: "hello", teammates: [],
    speaker: { id: randomUUID(), name: "Nova", role: "", personality: "", model: "fake-model", color: "green" as const, avatar: { kind: "initial" as const }, pinned: false, hidden: false, unread: false, paused: false, archivedAt: null, conversationId: conversation.id, threads: [], folders: [], threadMeta: {},
      settings: { reasoningEffort: null, fallbackModels: [], threadLimit: null, replyStyle: "default" as const, approval: { level: "ask" as const, allowlist: [] }, folder: { kind: "private" as const }, checkWork: { enabled: false, checker: "model", model: null }, keepWarm: "default" as const }, createdAt: 0, extensions: {} } };
  const feature = { ...hello, tools: () => [{ name: "hello_wave", description: "Wave.", parameters: { type: "object", properties: {} }, approval: "never" as const, run: () => "Nova waved." }] };
  gateway.script([{ calls: [{ name: "hello_wave", arguments: {} }] }, { text: "I waved." }]);
  await service.send(conversation.id, "Say hello", "fake-model", undefined, { tools: [toolSession(feature, feature.tools(), plan)] });
  await expect.poll(() => service.activeState(), { timeout: 20_000 }).toEqual([]);
  const [first, reply] = gateway.completions();
  expect(JSON.stringify(first?.tools)).toContain("hello_wave");
  expect(JSON.stringify(reply?.messages)).toContain("Nova waved.");
  expect(service.approvals.list()).toEqual([]);
});
it("shows each local tool request to beforeTool listeners before its approval, even once allowed, and a failing listener never blocks it", async () => {
  const { service, gateway, conversation, root, events } = await setup();
  const seen: { conversationId: string; runId: string; tool: string; path: unknown; existed: boolean; pending: boolean }[] = [];
  service.listen({
    beforeTool: async (conversationId, runId, request) => {
      const existed = await readFile(join(root, String(request.arguments.path))).then(() => true, () => false);
      seen.push({ conversationId, runId, tool: request.tool, path: request.arguments.path, existed, pending: service.approvals.current() !== null });
    },
  });
  service.listen({ beforeTool: () => { throw new Error("Snapshot failed."); } });
  gateway.script([{ calls: [{ name: "write", arguments: { path: "one.txt", content: "1" } }] }, { calls: [{ name: "write", arguments: { path: "two.txt", content: "2" } }] }, { text: "Done." }]);
  const chat = await service.send(conversation.id, "Write two files", "fake-model");
  service.approvals.decide((await pendingTool(service, "write")).id, "allow-chat");
  await expect.poll(() => service.activeState(), { timeout: 20_000 }).toEqual([]);
  const runId = chat.runs.at(-1)!;
  expect(seen).toEqual([
    { conversationId: conversation.id, runId, tool: "write", path: "one.txt", existed: false, pending: false },
    { conversationId: conversation.id, runId, tool: "write", path: "two.txt", existed: false, pending: false },
  ]);
  expect(await readFile(join(root, "two.txt"), "utf8")).toBe("2");
  expect(events.filter((event) => event.type === "error" && event.message === "Snapshot failed.")).toHaveLength(2);
});
it("ends a turn the app quits during as interrupted, never as stopped by the person", async () => {
  const context = await setup();
  context.gateway.script([{ text: "Never finishes.", delayMs: 60_000 }]);
  await context.service.send(context.conversation.id, "A long job", "fake-model");
  await expect.poll(() => context.gateway.completions().length, { timeout: 20_000 }).toBe(1);
  await context.service.close();
  const history = await context.service.store.history(context.conversation.id);
  expect(history[0]?.events.findLast((event) => event.type === "run_end")).toMatchObject({ status: "interrupted" });
});
