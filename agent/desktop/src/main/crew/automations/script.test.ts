import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { decision, runScript } from "./script.js";

let dir: string;
beforeEach(async () => { dir = await mkdtemp(join(tmpdir(), "crew-script-")); });
afterEach(async () => { await rm(dir, { recursive: true, force: true }); });

describe("runScript", () => {
  it("runs shell in the bot's folder and decides whether the model runs", async () => {
    const result = await runScript({ source: `const out = await shell("pwd && echo " + args.word); log(out.stdout.trim()); return out.code === 0 ? "Saw " + args.word : false;`, tools: ["shell"], args: { word: "hi" } }, dir);
    expect(result).toMatchObject({ run: true, note: "Saw hi" });
    expect(result.output).toContain("hi");
    expect(result.output).toContain(dir.split("/").at(-1));
  });

  it("refuses a tool the program did not declare and skips the model when told", async () => {
    await expect(runScript({ source: `await shell("echo x");`, tools: [], args: {} }, dir)).rejects.toThrow(/did not declare shell/);
    expect(await runScript({ source: `return false;`, tools: [], args: {} }, dir)).toMatchObject({ run: false });
  });

  it("hears the event and keeps its state between runs (D-041)", async () => {
    const source = `const type = JSON.parse(event).type; state.seen = [...new Set([...(state.seen ?? []), type])]; return state.seen.length >= 2 ? "Both arrived" : false;`;
    const first = await runScript({ source, tools: [], args: {} }, dir, undefined, { event: JSON.stringify({ type: "e1" }) });
    expect(first).toMatchObject({ run: false, state: { seen: ["e1"] } });
    const again = await runScript({ source, tools: [], args: {} }, dir, undefined, { event: JSON.stringify({ type: "e1" }), state: first.state });
    expect(again).toMatchObject({ run: false });
    const second = await runScript({ source, tools: [], args: {} }, dir, undefined, { event: JSON.stringify({ type: "e2" }), state: again.state });
    expect(second).toMatchObject({ run: true, note: "Both arrived", state: { seen: ["e1", "e2"] } });
    await expect(runScript({ source: `state.big = "x".repeat(70000); return false;`, tools: [], args: {} }, dir)).rejects.toThrow(/64 KB/);
  });

  it("reports a program's own error", async () => {
    await expect(runScript({ source: `throw new Error("nope")`, tools: [], args: {} }, dir)).rejects.toThrow(/failed: nope/);
  });

  it("normalizes decisions", () => {
    expect(decision({ run: true, note: " n " })).toEqual({ run: true, note: "n" });
    expect(decision(null)).toEqual({ run: false });
    expect(decision({ count: 2 })).toEqual({ run: true, note: "{\"count\":2}" });
  });
});
