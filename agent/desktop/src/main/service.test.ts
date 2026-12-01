import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { startFakeGateway, type FakeGateway } from "../../../src/testing/fake-gateway.js";
import type { DesktopEvent } from "../shared.js";
import { DesktopService, runnerEnvironment } from "./service.js";
import { ConversationStore } from "./storage.js";

let service: DesktopService | undefined;
let gateway: FakeGateway | undefined;
let root: string | undefined;
afterEach(async () => { await service?.close(); await gateway?.close(); if (root) await rm(root, { recursive: true, force: true }); });
async function setup() {
  root = await mkdtemp(join(tmpdir(), "exp-desktop-service-"));
  gateway = await startFakeGateway();
  const events: DesktopEvent[] = [];
  const env = { PATH: process.env.PATH, HOME: root, EXP_CODE_HOME: join(root, "config"), EXP_API_KEY: "xpl_desktop_test_only", EXP_CODE_BASE_URL: gateway.baseUrl };
  service = new DesktopService(new ConversationStore(join(root, "conversations")), resolve("../dist/runner.mjs"), env, (event) => events.push(event));
  await service.initialize();
  const conversation = await service.store.create(root);
  return { service, gateway, events, conversation, env, root };
}
it("runs the real bundled agent, writes a local file, and resumes its saved context", async () => {
  const context = await setup();
  context.gateway.script([{ calls: [{ name: "write", arguments: { path: "result.txt", content: "desktop works" } }] }, { text: "Created result.txt" }]);
  await context.service.send(context.conversation.id, "Write a result file", "fake-model");
  await expect.poll(() => context.service.activeState(), { timeout: 20_000 }).toBeNull();
  expect(await readFile(join(context.root, "result.txt"), "utf8")).toBe("desktop works");
  expect(context.events.some((event) => event.type === "events" && event.events.some((item) => item.type === "tool_end"))).toBe(true);
  const history = await context.service.store.history(context.conversation.id);
  expect(history[0]?.events.some((event) => event.type === "run_end" && event.status === "complete")).toBe(true);
  context.gateway.script([{ text: "I remember the file." }]);
  await context.service.send(context.conversation.id, "What did you create?", "fake-model");
  await expect.poll(() => context.service.activeState(), { timeout: 20_000 }).toBeNull();
  expect(JSON.stringify(context.gateway.completions().at(-1))).toContain("Write a result file");
  await context.service.close();
  service = new DesktopService(new ConversationStore(context.service.store.root), resolve("../dist/runner.mjs"), context.env, () => {});
  await service.initialize();
  expect((await service.store.history(context.conversation.id)).length).toBe(2);
});
it("refuses overlapping sends and cancels a real running tool", async () => {
  const context = await setup();
  context.gateway.script([{ calls: [{ name: "bash", arguments: { command: "sleep 30", timeout: 40 } }] }]);
  const first = context.service.send(context.conversation.id, "Wait", "fake-model");
  await expect(context.service.send(context.conversation.id, "Overlap", "fake-model")).rejects.toThrow("current run");
  await first;
  await expect.poll(() => context.events.some((event) => event.type === "events" && event.events.some((item) => item.type === "tool_start")), { timeout: 15_000 }).toBe(true);
  await context.service.stop();
  await expect.poll(() => context.service.activeState(), { timeout: 15_000 }).toBeNull();
  expect((await context.service.store.history(context.conversation.id))[0]?.events.some((event) => event.type === "run_end" && event.status === "aborted")).toBe(true);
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
  expect(context.service.activeState()).toBeNull();
  expect(context.gateway.completions()).toHaveLength(0);
});
