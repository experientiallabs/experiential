import { mkdtemp, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it } from "vitest";
import { FRAMES_PER_CONVERSATION, FrameStore, isFrameId } from "./frames.js";
import type { CapturedFrame } from "./types.js";

let root: string;
beforeEach(async () => { root = await mkdtemp(join(tmpdir(), "frames-")); });
afterEach(async () => { await rm(root, { recursive: true, force: true }); });
const frame = (n: number): CapturedFrame => ({ data: Buffer.from(`picture ${n}`), mimeType: "image/png", width: 640, height: 400 });

it("saves frames per conversation, skips an unchanged picture, and reads them back after a restart", async () => {
  const store = new FrameStore(root);
  const first = await store.add("chat-1", "bot-1", frame(1), "Screenshot");
  expect(first.unchanged).toBe(false);
  expect(isFrameId(first.record.id)).toBe(true);
  const again = await store.add("chat-1", "bot-1", frame(1), "Screenshot");
  expect(again).toEqual({ record: first.record, unchanged: true });
  await store.add("chat-1", null, frame(2), "Pointed at");
  const reopened = new FrameStore(root);
  expect((await reopened.list("chat-1")).map((entry) => entry.caption)).toEqual(["Screenshot", "Pointed at"]);
  expect((await reopened.read(first.record)).toString()).toBe("picture 1");
  expect(await reopened.dataUrl(first.record)).toBe(`data:image/png;base64,${Buffer.from("picture 1").toString("base64")}`);
  expect(await reopened.find("chat-2", first.record.id)).toBeNull();
  expect(await reopened.find("chat-1", "../../etc/passwd")).toBeNull();
});

it("keeps the newest frames only and deletes a conversation's frames", async () => {
  const store = new FrameStore(root);
  for (let n = 0; n < FRAMES_PER_CONVERSATION + 3; n++) await store.add("chat-1", "bot-1", frame(n), `Step ${n}`);
  const list = await store.list("chat-1");
  expect(list).toHaveLength(FRAMES_PER_CONVERSATION);
  expect(list[0]!.caption).toBe("Step 3");
  expect((await readdir(join(root, "chat-1"))).length).toBe(FRAMES_PER_CONVERSATION + 1);
  await store.remove("chat-1");
  expect(await store.list("chat-1")).toEqual([]);
  await expect(store.add("../escape", null, frame(1), "x")).rejects.toThrow(/Unknown conversation/);
});
