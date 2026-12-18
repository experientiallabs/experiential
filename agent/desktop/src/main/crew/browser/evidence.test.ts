import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { StepEvidence, tarArchive } from "./evidence.js";

it("keeps a picture and a log line per step, exports them as a tar and forgets a deleted chat", async () => {
  const root = await mkdtemp(join(tmpdir(), "bb-steps-"));
  try {
    const steps = new StepEvidence(root);
    const record = await steps.record("chat-1", { botId: "b1", tool: "browser_click", url: "https://example.com/", summary: "Clicked Send." }, { data: Buffer.from("jpeg-1"), width: 1280, height: 800 }, "Clicked · Send");
    expect(record?.caption).toBe("Clicked · Send");
    expect(await steps.record("chat-1", { botId: "b1", tool: "browser_read", url: "https://example.com/", summary: "Read." }, null, "Read")).toBeNull();
    const lines = (await steps.lines("chat-1")).trim().split("\n").map((line) => JSON.parse(line));
    expect(lines).toMatchObject([{ tool: "browser_click", frameId: record!.id }, { tool: "browser_read", frameId: null }]);
    const archive = join(root, "out.tar");
    await steps.exportTar("chat-1", archive);
    const tar = await readFile(archive);
    expect(tar.subarray(0, 11).toString()).toBe("steps.jsonl");
    expect(tar.includes(Buffer.from("jpeg-1"))).toBe(true);
    await steps.remove("chat-1");
    expect(await steps.lines("chat-1")).toBe("");
    expect(await steps.frames.list("chat-1")).toEqual([]);
    await expect(steps.lines("../x")).rejects.toThrow(/Unknown conversation/);
  } finally { await rm(root, { recursive: true, force: true }); }
});

it("writes ustar headers with valid checksums and 512-byte blocks", () => {
  const tar = tarArchive([{ name: "a.txt", data: Buffer.from("hello") }]);
  expect(tar.length).toBe(512 + 512 + 1024);
  const header = tar.subarray(0, 512);
  const stored = parseInt(header.subarray(148, 154).toString(), 8);
  let sum = 0;
  for (let index = 0; index < 512; index++) sum += index >= 148 && index < 156 ? 32 : header[index]!;
  expect(stored).toBe(sum);
  expect(header.subarray(257, 262).toString()).toBe("ustar");
});
