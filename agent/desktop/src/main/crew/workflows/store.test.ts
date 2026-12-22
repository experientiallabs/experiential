import { describe, expect, it } from "vitest";
import { checkWorkflow } from "./format.js";
import { shaOf, STEPS_FILE, WorkflowStore } from "./store.js";
import { memoryFiles } from "./testing.js";
import type { RunRecord } from "./types.js";

const flow = (name: string) => checkWorkflow({ version: 1, name, summary: `Do ${name}`, inputs: [], steps: [{ id: "s1", label: "x", kind: "shell", command: "make" }] });

describe("workflow store", () => {
  it("keeps a readable steps file beside the JSON on every change, undo included (GP-21)", async () => {
    const text = new Map<string, string>();
    const store = new WorkflowStore({ ...memoryFiles(), writeText: async (file, value) => { text.set(file, value); } });
    const { undo } = await store.save(flow("build"), false);
    expect(text.get(STEPS_FILE)).toContain("## /build");
    expect(text.get(STEPS_FILE)).toContain("1. [shell] Run make");
    await store.undo(undo);
    expect(text.get(STEPS_FILE)).not.toContain("## /build");
  });
  it("saves, names uniquely, and refuses a chosen name that is taken", async () => {
    const store = new WorkflowStore(memoryFiles());
    expect((await store.save(flow("build"), false)).workflow.name).toBe("build");
    expect((await store.save(flow("build"), false)).workflow.name).toBe("build-2");
    await expect(store.save(flow("build"), true)).rejects.toThrow(/already exists/);
  });
  it("undoes a save, a rename and a remove exactly", async () => {
    const store = new WorkflowStore(memoryFiles());
    const { undo: unsave } = await store.save(flow("build"), false);
    const saved = (await store.get("build"))!;
    const renamed = await store.rename("build", "make-it", shaOf(saved));
    expect(await store.get("build")).toBeNull();
    expect(await store.undo(renamed.undo)).toBe("Named it build again.");
    expect((await store.get("build"))?.summary).toBe("Do build");
    const removal = await store.remove("build", shaOf((await store.get("build"))!));
    expect(await store.all()).toEqual([]);
    await store.undo(removal);
    expect(await store.get("build")).toEqual(saved);
    await expect(store.undo(removal)).rejects.toThrow(/no longer/);
    await expect(store.undo(unsave)).resolves.toBe("Removed build.");
  });
  it("refuses changes to a copy changed since", async () => {
    const store = new WorkflowStore(memoryFiles());
    const { undo } = await store.save(flow("build"), false);
    const sha = shaOf((await store.get("build"))!);
    await store.replace("build", (workflow) => ({ ...workflow, summary: "Changed" }), "Restored.");
    await expect(store.remove("build", sha)).rejects.toThrow(/changed since/);
    await expect(store.undo(undo)).rejects.toThrow(/changed since/);
  });
  it("keeps 200 workflows and 12 runs each", async () => {
    const files = memoryFiles();
    files.data.set("workflows.json", JSON.stringify({ version: 1, workflows: Array.from({ length: 200 }, (_, index) => flow(`w${index}`)) }));
    const store = new WorkflowStore(files);
    await expect(store.save(flow("one-more"), false)).rejects.toThrow(/200 saved workflows/);
    for (let index = 0; index < 14; index += 1) {
      await store.putRun({ token: `wr-run${index}aa`, name: "w1", startedAt: index } as RunRecord);
    }
    const runs = await store.runs("w1");
    expect(runs).toHaveLength(12);
    expect(runs[0]!.token).toBe("wr-run13aa");
    expect(await store.run("wr-run0aa")).toBeNull();
  });
  it("skips a damaged entry and keeps settings", async () => {
    const files = memoryFiles();
    files.data.set("workflows.json", JSON.stringify({ version: 1, workflows: [flow("ok"), { name: "broken" }] }));
    const store = new WorkflowStore(files);
    expect((await store.all()).map((item) => item.name)).toEqual(["ok"]);
    expect(await store.settings()).toEqual({ offer: true });
    await store.setSettings({ offer: false });
    expect(await store.settings()).toEqual({ offer: false });
  });
});
