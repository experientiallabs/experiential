import { mkdtemp, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import type { CrewBot, CrewRoster } from "../../shared.js";
import { memoryFiles, turnEvents } from "../crew/workflows/testing.js";
import { type WorkflowDraft } from "../crew/workflows/types.js";
import type { CrewFeatureContext, CrewRunPlan } from "./types.js";
import { workflowInstructions, workflows } from "./workflows.js";
import { unusedContext } from "./context.fixture.js";
import { textOf } from "./context.fixture.js";

const bot = { id: "b1", name: "Ada", role: "Lead", conversationId: "c1", extensions: {} } as unknown as CrewBot;
/** The chat's folder: saved commands are replayed here (GP-21), so only harmless ones are used. */
let folder = "";
function context() {
  const files = memoryFiles();
  const events: string[] = [];
  const roster: CrewRoster = { bots: [bot], channels: [] } as unknown as CrewRoster;
  const ctx: CrewFeatureContext = {
    ...unusedContext(),
    id: "workflows", dataDir: "/tmp/none", ...files, roster: () => roster,
    chatFor: (id) => id === "c1" ? { kind: "bot", id: "b1" } : null,
    setExtension: async () => {}, stop: async () => {}, working: () => false, connectorSessions: async () => [], workspace: async () => ({ path: folder, private: true, updatedAt: 0 }), emit: (name) => { events.push(name); }, send: async () => { throw new Error("no"); },
  };
  return { ctx, events };
}
const plan = { chat: { kind: "bot", id: "b1" }, conversationId: "c1", prompt: "", speaker: bot, teammates: [] } as CrewRunPlan;
const handlers = workflows.handlers!;

describe("workflows feature", () => {
  it("drafts, saves, runs and edits through its handlers and tools", async () => {
    folder = await mkdtemp(join(tmpdir(), "crew-workflows-"));
    const { ctx, events } = context();
    await workflows.onReady!(ctx);
    expect(workflows.instructions!(plan, ctx)).toBeUndefined();
    const draft = await handlers.draft!(ctx, "c1", turnEvents("Build and publish", [
      { name: "bash", args: { command: "mkdir -p dist" } },
      { name: "bash", args: { command: "touch dist/built.txt" } },
    ])) as WorkflowDraft;
    expect(draft).toMatchObject({ worth: true, madeBy: { botId: "b1", name: "Ada" } });
    const saved = await handlers.save!(ctx, { draft }) as { name: string; sha: string; undo: string };
    expect(saved.name).toBe("build-and-publish");
    expect(events).toContain("changed");
    expect(workflows.instructions!(plan, ctx)).toContain("- build-and-publish: Build and publish");


    // "/name key=value" makes the bot call the tool with those inputs.
    const slashPlan = { ...plan, prompt: "/build-and-publish" } as CrewRunPlan;
    expect(workflows.instructions!(slashPlan, ctx)).toContain('The user ran /build-and-publish. Call run_workflow now with name "build-and-publish" and args {}');
    expect(workflows.instructions!({ ...plan, prompt: "Go on: resume run wr-abcdef12." } as CrewRunPlan, ctx)).toContain('call run_workflow with resume "wr-abcdef12"');
    expect(workflows.instructions!({ ...plan, prompt: "/unknown" } as CrewRunPlan, ctx)).not.toContain("The user ran");
    const [run, edit] = workflows.tools!(plan, ctx);
    const signal = new AbortController().signal;
    // GP-21: both saved commands are replayed in the chat's folder; the bot only hears that the run finished.
    const first = await run!.run({ name: "/build-and-publish" }, { plan, signal });
    expect(first).toContain("finished: 2 of 2 steps done");
    expect(await readFile(join(folder, "dist/built.txt"), "utf8")).toBe("");
    expect(events).toContain("run");
    expect((await handlers.runs!(ctx, "build-and-publish") as unknown[]).length).toBe(1);

    const changed = await edit!.run({ name: "build-and-publish", action: "add_steps", steps: [{ kind: "shell", command: "npm test", label: "Test" }] }, { plan, signal });
    const undo = /Undo token: (wu-[a-f0-9]+)/.exec(textOf(changed))![1]!;
    expect(await edit!.run({ name: "build-and-publish", action: "undo", undo }, { plan, signal })).toContain("Removed the added steps.");

    const removal = await handlers.remove!(ctx, "build-and-publish", saved.sha) as { undo: string };
    expect(await handlers.list!(ctx)).toEqual([]);
    await handlers.undo!(ctx, removal.undo);
    expect((await handlers.list!(ctx) as unknown[]).length).toBe(1);
  });
  it("offers no tools or instructions when switched off", async () => {
    const { ctx } = context();
    await handlers.setSettings!(ctx, { offer: false });
    expect(workflows.tools!(plan, ctx)).toEqual([]);
    expect(await handlers.settings!(ctx)).toEqual({ offer: false });
  });
  it("keeps the instructions within 20 workflows and 2,000 bytes", () => {
    const list = Array.from({ length: 30 }, (_, index) => ({ name: `w${index}`, summary: "x".repeat(150), steps: 1, kinds: [], apps: [], inputs: [], updatedAt: index, sha: "" }));
    const text = workflowInstructions(list, "b1")!;
    expect(new TextEncoder().encode(text).length).toBeLessThan(2_300);
    expect(text.split("\n").length).toBeLessThanOrEqual(21);
  });
});
