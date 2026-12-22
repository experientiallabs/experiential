import { SessionManager } from "@earendil-works/pi-coding-agent";
import { appendFile, mkdtemp, readFile, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { BRANCH_MARKER, continueFrom, hasEntry, sessionLeaf, sessionPath, toolResultText } from "./session-file.js";

let directory: string;
beforeEach(async () => { directory = await mkdtemp(join(tmpdir(), "crew-session-")); });
afterEach(async () => { await rm(directory, { recursive: true, force: true }); });

const ts = "2026-12-17T10:00:00.000Z";
const user = (id: string, parentId: string | null, text: string) =>
  ({ type: "message", id, parentId, timestamp: ts, message: { role: "user", content: [{ type: "text", text }], timestamp: 1 } });
const assistant = (id: string, parentId: string, text: string) => ({
  type: "message", id, parentId, timestamp: ts,
  message: {
    role: "assistant", content: [{ type: "text", text }], api: "openai-completions", provider: "experiential", model: "m",
    usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
    stopReason: "stop", timestamp: 2,
  },
});

/** Two exchanges: u1 -> a1 -> u2 -> a2. */
async function writeSession(): Promise<void> {
  const lines = [
    { type: "session", version: 3, id: "sess-1", timestamp: ts, cwd: directory },
    user("u1", null, "first question"), assistant("a1", "u1", "first answer"),
    user("u2", "a1", "second question"), assistant("a2", "u2", "second answer"),
  ];
  await writeFile(sessionPath(directory), `${lines.map((line) => JSON.stringify(line)).join("\n")}\n`);
}
const lines = async () => (await readFile(sessionPath(directory), "utf8")).trim().split("\n").map((line) => JSON.parse(line) as Record<string, unknown>);
const modelTexts = () => SessionManager.open(sessionPath(directory)).buildSessionContext().messages.map((message) => {
  const content = (message as { content: string | { type: string; text?: string }[] }).content;
  return typeof content === "string" ? content : content.map((part) => part.text ?? "").join("");
});

describe("sessionLeaf", () => {
  it("is the last entry, never the header", async () => {
    expect(await sessionLeaf(directory)).toBeNull();
    await writeFile(sessionPath(directory), `${JSON.stringify({ type: "session", version: 3, id: "sess-1", timestamp: ts, cwd: directory })}\n`);
    expect(await sessionLeaf(directory)).toBeNull();
    await writeSession();
    expect(await sessionLeaf(directory)).toBe("a2");
    expect(await hasEntry(directory, "u2")).toBe(true);
    expect(await hasEntry(directory, "nope")).toBe(false);
  });

  it("tolerates a torn last line", async () => {
    await writeSession();
    await appendFile(sessionPath(directory), '{"type":"message","id":"u3","par');
    expect(await sessionLeaf(directory)).toBe("a2");
  });
});

describe("continueFrom", () => {
  it("appends a hidden marker under the parent that becomes the leaf", async () => {
    await writeSession();
    const id = await continueFrom(directory, "a1");
    const marker = (await lines()).at(-1)!;
    expect(marker).toMatchObject({ type: "custom", customType: BRANCH_MARKER, id, parentId: "a1" });
    expect(await sessionLeaf(directory)).toBe(id);
    // The original entries are never rewritten.
    expect((await lines()).slice(0, 5).map((line) => line.id)).toEqual(["sess-1", "u1", "a1", "u2", "a2"]);
  });

  it("gives the model only the path up to the parent", async () => {
    await writeSession();
    expect(modelTexts()).toEqual(["first question", "first answer", "second question", "second answer"]);
    await continueFrom(directory, "a1");
    expect(modelTexts()).toEqual(["first question", "first answer"]);
    // Switching back to the newer branch restores its context.
    await continueFrom(directory, "a2");
    expect(modelTexts()).toEqual(["first question", "first answer", "second question", "second answer"]);
  });

  it("writes nothing for an empty context on a missing transcript", async () => {
    expect(await continueFrom(directory, null)).toBeNull();
    await expect(stat(sessionPath(directory))).rejects.toMatchObject({ code: "ENOENT" });
    await expect(continueFrom(directory, "a1")).rejects.toThrow(/transcript is missing/);
    await expect(continueFrom(directory, null, "a summary")).rejects.toThrow(/transcript is missing/);
  });

  it("starts an empty context on an existing transcript", async () => {
    await writeSession();
    const id = await continueFrom(directory, null);
    expect((await lines()).at(-1)).toMatchObject({ id, parentId: null, customType: BRANCH_MARKER });
    expect(modelTexts()).toEqual([]);
  });

  it("appends a summary the model reads after an empty context", async () => {
    await writeSession();
    const id = await continueFrom(directory, null, "We talked about questions.");
    const [marker, note] = (await lines()).slice(-2);
    expect(marker).toMatchObject({ type: "custom", customType: BRANCH_MARKER, parentId: null });
    expect(note).toMatchObject({ type: "custom_message", customType: BRANCH_MARKER, id, parentId: marker!.id, display: false });
    expect(await sessionLeaf(directory)).toBe(id);
    const texts = modelTexts();
    expect(texts).toHaveLength(1);
    expect(texts[0]).toContain("We talked about questions.");
  });

  it("refuses a parent that is not in the transcript", async () => {
    await writeSession();
    const before = await readFile(sessionPath(directory), "utf8");
    await expect(continueFrom(directory, "gone")).rejects.toThrow(/no longer in the model's transcript/);
    expect(await readFile(sessionPath(directory), "utf8")).toBe(before);
  });

  it("keeps its marker on its own line after a torn last line", async () => {
    await writeSession();
    await appendFile(sessionPath(directory), '{"type":"message","id":"u3","par');
    const id = await continueFrom(directory, "a1");
    expect(await sessionLeaf(directory)).toBe(id);
    expect(modelTexts()).toEqual(["first question", "first answer"]);
  });
});

describe("toolResultText", () => {
  it("reads the whole text of one tool call's result, and null for an unknown call", async () => {
    const result = { type: "message", id: "r1", parentId: null, timestamp: ts,
      message: { role: "toolResult", toolCallId: "call_1", toolName: "read", content: [{ type: "text", text: "a".repeat(9000) }, { type: "text", text: "end" }], isError: false, timestamp: 3 } };
    await writeFile(sessionPath(directory), `${JSON.stringify(result)}\n`);
    expect(await toolResultText(directory, "call_1")).toBe(`${"a".repeat(9000)}\nend`);
    expect(await toolResultText(directory, "call_2")).toBeNull();
  });
});
