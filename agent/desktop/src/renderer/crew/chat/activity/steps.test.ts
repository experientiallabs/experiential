import { describe, expect, it } from "vitest";
import { end, events, run, say, done, tool } from "./fixtures.js";
import { handoffUsage, teammatesBadge } from "./handoffs.js";
import { planView } from "./plan.js";
import { currentStep, filesChanged, formatElapsed, livePhrase, narration, shortPath, stepLabel, turnElapsed, turnSteps } from "./steps.js";
import { liveness, presencePhrase, queueLine } from "./PresenceLine.js";

describe("step names", () => {
  it("names each tool in plain words", () => {
    expect(stepLabel("bash", { command: "ls" })).toBe("Ran a command");
    expect(stepLabel("read", { path: "src/app.ts" })).toBe("Read src/app.ts");
    expect(stepLabel("edit", { path: "notes.md" })).toBe("Edited notes.md");
    expect(stepLabel("write", { file_path: "a.txt" })).toBe("Wrote a.txt");
    expect(stepLabel("web_search", { query: "vite 7" })).toBe("Searched the web for “vite 7”");
    expect(stepLabel("web_fetch", { url: "https://example.com/a" })).toBe("Opened example.com");
    expect(stepLabel("github__create_issue", {})).toBe("Used create issue");
    expect(stepLabel("read", {})).toBe("Read a file");
  });
  it("shortens long paths to their last two parts", () => {
    expect(shortPath("/Users/someone/projects/a-long-project/src/components/App.tsx")).toBe("…/components/App.tsx");
    expect(shortPath("src/a.ts")).toBe("src/a.ts");
  });
  it("says what the bot is doing now", () => {
    expect(livePhrase({ name: "write", args: { path: "notes.md" } })).toBe("Writing notes.md");
    expect(livePhrase({ name: "bash", args: {} })).toBe("Running a command");
    expect(livePhrase({ name: "web_search", args: { query: "x" } })).toBe("Searching the web for “x”");
    expect(livePhrase(undefined)).toBe("Thinking it through");
    expect(livePhrase(undefined, true)).toBe("Writing a reply");
  });
});

describe("turn steps", () => {
  const log = events([run(), tool("1", "read", { path: "a.ts" }), done("1", "read"), tool("2", "edit", { path: "a.ts" }), done("2", "edit"),
    tool("3", "write", { path: "b.md" }), done("3", "write", "nope", true), tool("4", "todo_write", {}), tool("5", "bash", { command: "npm test" })]);
  it("skips tools with their own card and hidden tools, and marks unfinished steps", () => {
    const steps = turnSteps(log, true, new Set(["read"]));
    expect(steps.map((step) => [step.tool, step.status])).toEqual([["edit", "completed"], ["write", "failed"], ["bash", "running"]]);
    expect(currentStep(steps)?.tool).toBe("bash");
    expect(turnSteps(log, false).at(-1)?.status).toBe("no_result");
    expect(steps[2]?.detail).toBe("npm test");
  });
  it("counts files changed by successful writes and edits", () => {
    expect(filesChanged(turnSteps(log, false))).toEqual(["a.ts"]);
  });
});

describe("elapsed", () => {
  it("formats durations", () => {
    expect(formatElapsed(800)).toBe("1s");
    expect(formatElapsed(42_000)).toBe("42s");
    expect(formatElapsed(125_000)).toBe("2m 5s");
    expect(formatElapsed(180_000)).toBe("3m");
    expect(formatElapsed(3_840_000)).toBe("1h 4m");
  });
  it("measures from run start to run end", () => {
    expect(turnElapsed(events([run(), say("a"), end("complete")]))).toBe(2000);
    expect(turnElapsed([])).toBe(0);
  });
});

describe("narration", () => {
  it("folds text written before a later tool call into progress messages", () => {
    const log = events([run(), say("Let me look. "), tool("1", "read"), done("1", "read"), say("Now edit."), tool("2", "edit"), done("2", "edit"), say("All done.")]);
    expect(narration(log)).toEqual({ progress: ["Let me look.", "Now edit."], reply: "All done." });
  });
  it("keeps text after a silent tool call in one reply", () => {
    expect(narration(events([run(), tool("1", "read"), say("Hello "), say("there")]))).toEqual({ progress: [], reply: "Hello there" });
  });
  it("has no reply yet while the bot works after writing", () => {
    expect(narration(events([run(), say("Checking."), tool("1", "bash")]))).toEqual({ progress: ["Checking."], reply: "" });
  });
});

describe("plan", () => {
  const items = [{ content: "a", status: "completed" as const }, { content: "b", status: "in_progress" as const }, { content: "c", status: "pending" as const }];
  it("shows live states while running", () => {
    const plan = planView(items, true, undefined);
    expect(plan).toMatchObject({ state: "running", done: 1, total: 3 });
    expect(plan.steps.map((step) => step.state)).toEqual(["done", "in_progress", "todo"]);
  });
  it("marks what was left when the turn ended", () => {
    expect(planView(items, false, "error").steps.map((step) => step.state)).toEqual(["done", "failed", "not_finished"]);
    expect(planView(items, false, "aborted").state).toBe("stopped");
    expect(planView(items.map((item) => ({ ...item, status: "completed" as const })), false, "complete").state).toBe("done");
  });
});

describe("hand-offs", () => {
  it("reads each teammate's tokens and tools from the subagent report", () => {
    const output = "## Subagent 1: ana (m1, done)\nUsage: 2 model calls, 1,200 in / 340 out tokens, $0.01; tools: read, bash\nAll good.\n\n## Subagent 2: bo (m1, running)\n";
    const usage = handoffUsage(events([run(), tool("s", "subagent", { tasks: [] }), done("s", "subagent", output)]));
    expect(usage.get("s")).toEqual([{ input: 1200, output: 340, tools: ["read", "bash"] }, undefined]);
    expect(teammatesBadge(["done", "working"])).toBe("1/2 teammates");
    expect(teammatesBadge(["done"])).toBeNull();
  });
});

describe("presence", () => {
  it("lines up the queue", () => {
    expect(queueLine(0)).toBeNull();
    expect(queueLine(1)).toBe("Next: your request");
    expect(queueLine(3)).toBe("Next: your request, then 2 more");
  });
  it("speaks of liveness only when output is stale", () => {
    expect(liveness(0, 30_000)).toBeNull();
    expect(liveness(0, 130_000)).toBe("last output 2 min ago");
    expect(liveness(0, 6 * 60_000)).toBe("nothing new for 6 min");
  });
  it("derives the phrase from the running tool, else rotates", () => {
    expect(presencePhrase(events([run(), tool("1", "write", { path: "notes.md" })]), 3)).toBe("Writing notes.md");
    expect(presencePhrase(events([run()]), 0)).toBe("Thinking it through");
    expect(presencePhrase(events([run()]), 1)).toBe("Working on it");
    expect(presencePhrase(events([run(), say("Hi")]), 1)).toBe("Writing a reply");
  });
});
