import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { Conversation, CrewChat, Turn } from "../../shared.js";
import type { CrewFeatureContext } from "../crew-features/types.js";
import { BotApiService, configuredPort, curlCommand, DEFAULT_PORT, FENCED_PREFIX } from "./bot-api-service.js";

const BOT = "11111111-1111-4111-8111-111111111111";
const CONVERSATION = "22222222-2222-4222-8222-222222222222";
let dir = "";
afterEach(async () => { if (dir) await rm(dir, { recursive: true, force: true }); });

/** A context whose `send` records the fence state at the moment the run would be planned. */
async function fixture() {
  dir = await mkdtemp(join(tmpdir(), "botapi-svc-"));
  const seen: (string | undefined)[] = [];
  const turns: Turn[] = [];
  const conversation = { id: CONVERSATION, title: "Nova", workspace: dir, updatedAt: 0, runs: [] as string[] } as Conversation;
  let service!: BotApiService;
  const ctx = {
    id: "botapi", dataDir: dir,
    readJson: async (name: string, fallback: unknown) => { try { return JSON.parse(await readFile(join(dir, name), "utf8")); } catch { return fallback; } },
    writeJson: async (name: string, value: unknown) => writeFile(join(dir, name), JSON.stringify(value)),
    roster: () => ({ bots: [{ id: BOT, name: "Nova", conversationId: CONVERSATION }], channels: [] }),
    emit: () => {},
    send: async (_chat: CrewChat, prompt: string) => {
      seen.push(service.apiRun(CONVERSATION));
      const id = `run-${conversation.runs.length}`;
      conversation.runs.push(id);
      turns.push({ id, index: turns.length, events: [
        { seq: 0, ts: 1, type: "run_start", runId: id, model: "m", prompt, attachments: [], restored: false },
        { seq: 1, ts: 2, type: "text", delta: "Done." },
        { seq: 2, ts: 3, type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 1 },
      ] });
      return conversation;
    },
    app: { activeRuns: () => [], approvals: () => [], history: async () => turns, conversation: () => conversation, listen: () => {} },
  } as unknown as CrewFeatureContext;
  service = new BotApiService(ctx, { EXP_CODE_CREW_API_PORT: "0" });
  return { service, seen, turns };
}

describe("BotApiService", () => {
  it("reads the port setting", () => {
    expect(configuredPort({})).toBe(DEFAULT_PORT);
    expect(configuredPort({ EXP_CODE_CREW_API_PORT: "0" })).toBe(0);
    expect(() => configuredPort({ EXP_CODE_CREW_API_PORT: "70000" })).toThrow(/0 to 65535/);
    expect(curlCommand("http://127.0.0.1:1/x", "xcb_k")).toContain('Authorization: Bearer xcb_k');
  });

  it("listens on 127.0.0.1 only while a bot takes calls, and fences API runs", async () => {
    const { service, seen, turns } = await fixture();
    await service.start();
    expect((await service.view(BOT)).port).toBeNull();
    const minted = await service.setEnabled(BOT, true);
    expect("key" in minted && minted.key).toBeTruthy();
    expect(minted.url).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/hooks\/api\/bots\//);
    const key = (minted as { key: string }).key;
    const response = await fetch(minted.url!, { method: "POST", headers: { authorization: `Bearer ${key}`, "content-type": "text/plain" }, body: "hi" });
    expect(response.status).toBe(200);
    expect(await response.json()).toMatchObject({ reply: "Done.", thread: "run-0", message: "run-0" });
    expect(seen).toEqual(["fenced"]);
    expect(service.apiRun(CONVERSATION)).toBeUndefined();
    expect((turns[0]!.events[0] as { prompt: string }).prompt).toBe(`${FENCED_PREFIX}hi`);

    await service.setActsAsYou(BOT, true);
    await fetch(minted.url!, { method: "POST", headers: { authorization: `Bearer ${key}`, "content-type": "application/json" }, body: JSON.stringify({ text: "again", thread: "run-0" }) });
    expect(seen).toEqual(["fenced", "as-you"]);
    const thread = await (await fetch(`${minted.url}?thread=run-0`, { headers: { authorization: `Bearer ${key}` } })).json() as { messages: { text: string }[] };
    expect(thread.messages.map((message) => message.text)).toEqual(["hi", "again"]);

    const off = await service.setEnabled(BOT, false);
    expect(off.port).toBeNull();
    await expect(fetch(minted.url!)).rejects.toThrow();
  });
});
