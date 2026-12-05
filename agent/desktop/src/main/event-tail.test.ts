import { appendFile, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { EventTail } from "./event-tail.js";

it("reassembles a split UTF-8 event and never delivers a line twice", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-tail-"));
  try {
    const path = join(root, "events.jsonl"); const tail = new EventTail(path);
    expect(await tail.read()).toEqual([]);
    const event = { seq: 1, ts: 1, type: "text", delta: "Hello 🌍" };
    const bytes = Buffer.from(`${JSON.stringify(event)}\n`);
    const split = bytes.indexOf(Buffer.from("🌍")) + 2;
    await writeFile(path, bytes.subarray(0, split));
    expect(await tail.read()).toEqual([]);
    await appendFile(path, bytes.subarray(split));
    expect(await tail.read()).toEqual([event]);
    expect(await tail.read()).toEqual([]);
    await appendFile(path, `${JSON.stringify(event)}\n`);
    expect(await tail.read()).toEqual([]);
  } finally { await rm(root, { recursive: true, force: true }); }
});
