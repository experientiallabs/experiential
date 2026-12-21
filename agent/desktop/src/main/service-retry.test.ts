import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, expect, it } from "vitest";
import { startFakeGateway, type FakeGateway } from "../../../src/testing/fake-gateway.js";
import type { DesktopEvent } from "../shared.js";
import { DesktopService, RERUN_FILE } from "./service.js";
import { ConversationStore } from "./storage.js";

let service: DesktopService | undefined;
let gateway: FakeGateway | undefined;
let root: string | undefined;
afterEach(async () => { await service?.close(); await gateway?.close(); if (root) await rm(root, { recursive: true, force: true }); });

async function setup() {
  root = await mkdtemp(join(tmpdir(), "exp-desktop-retry-"));
  gateway = await startFakeGateway();
  const events: DesktopEvent[] = [];
  const env: NodeJS.ProcessEnv = { PATH: process.env.PATH, HOME: root, EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl };
  const credentials = { hostedKey: "xpl_desktop_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" };
  service = new DesktopService(new ConversationStore(join(root, "conversations"), root), resolve("dist/runtime/desktop-runner.mjs"), env, (event) => events.push(event), async () => credentials);
  await service.initialize();
  return { service, gateway, events, conversation: await service.store.create(root) };
}
const idle = (service: DesktopService) => expect.poll(() => service.activeState(), { timeout: 20_000 }).toEqual([]);
/** How often the person's message reaches the model in a request. */
function userCopies(completion: Record<string, unknown> | undefined, text: string): number {
  const messages = (completion?.messages ?? []) as { role: string; content: unknown }[];
  return messages.filter((message) => message.role === "user" && JSON.stringify(message.content).includes(text)).length;
}

it("reruns a failed latest turn once, however often Retry is asked, without a second copy of the message", async () => {
  const { service, gateway, events, conversation } = await setup();
  // A refusal the agent does not retry on its own: the turn ends with an error.
  gateway.script([{ status: 400, error: "bad request" }]);
  await service.send(conversation.id, "Summarize the repo", "fake-model", undefined, { rerunnable: true });
  await idle(service);
  const failed = service.store.get(conversation.id).runs[0]!;
  const before = gateway.completions().length;

  gateway.script([{ text: "Here is the summary." }]);
  // A double click: both calls start the same one rerun.
  const [first, second] = await Promise.all([service.retry(conversation.id), service.retry(conversation.id)]);
  expect(second).toBe(first);
  // A third call while the rerun runs starts nothing either.
  await service.retry(conversation.id);
  await idle(service);
  const runs = service.store.get(conversation.id).runs;
  expect(runs).toHaveLength(2);
  expect(gateway.completions()).toHaveLength(before + 1);
  expect(userCopies(gateway.completions().at(-1), "Summarize the repo")).toBe(1);

  // The rerun names the turn it answered again, live and in history.
  const retried = runs[1]!;
  expect(JSON.parse(await readFile(join(service.store.runDirectory(conversation.id, retried), RERUN_FILE), "utf8"))).toMatchObject({ retryOf: failed });
  expect(events.some((event) => event.type === "events" && event.runId === retried && event.retryOf === failed)).toBe(true);
  const history = await service.store.history(conversation.id);
  expect(history.map((turn) => turn.retryOf)).toEqual([undefined, failed]);

  // The latest turn finished: a late Retry changes nothing.
  await service.retry(conversation.id);
  expect(service.activeState()).toEqual([]);
  expect(service.store.get(conversation.id).runs).toHaveLength(2);
});

it("leaves a finished turn alone and refuses a conversation with no turns", async () => {
  const { service, gateway, conversation } = await setup();
  await expect(service.retry(conversation.id)).rejects.toThrow(/nothing to try again/);
  gateway.script([{ text: "Hi." }]);
  await service.send(conversation.id, "Hello", "fake-model", undefined, { rerunnable: true });
  await idle(service);
  await service.retry(conversation.id);
  expect(service.activeState()).toEqual([]);
  expect(service.store.get(conversation.id).runs).toHaveLength(1);
});

it("puts the transcript back when a retry cannot start, so the next message still follows the failed turn", async () => {
  const { service, gateway, conversation } = await setup();
  gateway.script([{ status: 400, error: "bad request" }]);
  await service.send(conversation.id, "Summarize the repo", "fake-model", undefined, { rerunnable: true });
  await idle(service);
  await expect(service.retry(conversation.id, "no-such-model")).rejects.toThrow();
  gateway.script([{ text: "Done." }]);
  await service.send(conversation.id, "Now list the files", "fake-model");
  await idle(service);
  expect(userCopies(gateway.completions().at(-1), "Summarize the repo")).toBe(1);
});

it("replays the messages sent into a failed turn when it runs again, once each", async () => {
  const { service, gateway, events, conversation } = await setup();
  // The model runs a command, the person steers, and the next request is refused: the turn fails.
  gateway.script([{ calls: [{ name: "bash", arguments: { command: "true" } }] }, { status: 400, error: "bad request" }]);
  await service.send(conversation.id, "Summarize the repo", "fake-model", undefined, { rerunnable: true });
  // The command waits for approval: the turn is working when the person steers.
  await expect.poll(() => service.approvals.current()?.tool, { timeout: 20_000 }).toBe("bash");
  const steered = service.steer(conversation.id, "Only the src folder, please.");
  await expect.poll(() => events.some((event) => event.type === "events" && event.events.some((item) => item.type === "user_message")), { timeout: 20_000 }).toBe(true);
  service.approvals.decide(service.approvals.current()!.id, "allow-once");
  expect(await steered).toBe(true);
  await idle(service);
  expect(JSON.stringify(gateway.completions().at(-1))).toContain("Only the src folder, please.");

  gateway.script([{ text: "Here is the summary of src." }]);
  await service.retry(conversation.id);
  await idle(service);
  const rerun = gateway.completions().at(-1);
  expect(userCopies(rerun, "Summarize the repo")).toBe(1);
  expect(userCopies(rerun, "Only the src folder, please.")).toBe(1);
  expect(JSON.stringify(rerun).split("Only the src folder, please.").length - 1).toBe(1);
});

it("runs a failed turn again even when its message and a steered message together pass the one-message limit", async () => {
  const { service, gateway, events, conversation } = await setup();
  const first = `Summarize the repo ${"a".repeat(60_000)}`;
  const steer = `Only the src folder ${"b".repeat(60_000)}`;
  gateway.script([{ calls: [{ name: "bash", arguments: { command: "true" } }] }, { status: 400, error: "bad request" }]);
  await service.send(conversation.id, first, "fake-model", undefined, { rerunnable: true });
  await expect.poll(() => service.approvals.current()?.tool, { timeout: 20_000 }).toBe("bash");
  const steered = service.steer(conversation.id, steer);
  await expect.poll(() => events.some((event) => event.type === "events" && event.events.some((item) => item.type === "user_message")), { timeout: 20_000 }).toBe(true);
  service.approvals.decide(service.approvals.current()!.id, "allow-once");
  expect(await steered).toBe(true);
  await idle(service);

  gateway.script([{ text: "Done." }]);
  await service.retry(conversation.id);
  await idle(service);
  const rerun = JSON.stringify(gateway.completions().at(-1));
  expect(rerun).toContain("Only the src folder");
});
