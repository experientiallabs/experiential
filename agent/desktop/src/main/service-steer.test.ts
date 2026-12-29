import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";
import { startFakeGateway, type FakeGateway } from "../../../src/testing/fake-gateway.js";
import type { DesktopEvent } from "../shared.js";
import { DesktopService } from "./service.js";
import { ConversationStore } from "./storage.js";

let service: DesktopService | undefined;
let gateway: FakeGateway | undefined;
let root: string | undefined;
afterEach(async () => { await service?.close(); await gateway?.close(); if (root) await rm(root, { recursive: true, force: true }); });

/**
 * A runner that is already finishing: it never reads its inbox again, and reports its end once a message lands there. The real
 * runner stops reading its inbox before its last file listing, so a message sent then lands here.
 */
const FINISHING_RUNNER = `
import { appendFileSync, existsSync, mkdirSync } from "node:fs";
import { join } from "node:path";
const [runId, , sessionDir] = process.argv.slice(2);
const directory = join(sessionDir, "runs", runId);
mkdirSync(directory, { recursive: true });
const events = join(directory, "events.jsonl");
const write = (seq, body) => appendFileSync(events, JSON.stringify({ seq, ts: Date.now(), ...body }) + "\\n");
write(1, { type: "run_start", runId, model: "fake-model", prompt: "Summarize the repo", attachments: [], restored: false });
// It ends once a message has been written to its inbox, without reading it (no fixed delay, so a slow machine cannot end it first).
const wait = setInterval(() => {
  if (!existsSync(join(directory, "inbox.jsonl"))) return;
  clearInterval(wait);
  write(2, { type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 1 });
  process.exit(0);
}, 50);
`;

it("reports a message the finishing turn never read as not delivered, so it is queued instead of lost", async () => {
  root = await mkdtemp(join(tmpdir(), "exp-desktop-steer-"));
  gateway = await startFakeGateway();
  const runner = join(root, "finishing-runner.mjs");
  await writeFile(runner, FINISHING_RUNNER);
  const events: DesktopEvent[] = [];
  const env: NodeJS.ProcessEnv = { PATH: process.env.PATH, HOME: root, EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl };
  const credentials = { hostedKey: "xpl_desktop_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" };
  service = new DesktopService(new ConversationStore(join(root, "conversations"), root), runner, env, (event) => events.push(event), async () => credentials);
  await service.initialize();
  const conversation = await service.store.create(root);
  await service.send(conversation.id, "Summarize the repo", "fake-model");
  await expect.poll(() => events.some((event) => event.type === "events" && event.events.some((item) => item.type === "run_start")), { timeout: 10_000 }).toBe(true);
  expect(service.isWorking(conversation.id)).toBe(true);
  expect(await service.steer(conversation.id, "Only the src folder, please.")).toBe(false);
});
