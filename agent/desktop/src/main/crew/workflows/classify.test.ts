import { describe, expect, it } from "vitest";
import { actionCount, classify, runSteps, toolCalls } from "./classify.js";
import { turnEvents } from "./testing.js";

const call = (name: string, args: Record<string, unknown>) => ({ id: "t", name, args, output: "", done: true, error: false });

describe("step classification", () => {
  it("drops folder reads, setup noise and its own tools", () => {
    for (const [name, args] of [["read", { path: "a" }], ["ls", {}], ["bash", { command: "cd src && pwd" }], ["run_workflow", { name: "x" }], ["todo_write", {}]] as const) {
      expect(classify(call(name, args))).toBeNull();
    }
  });
  it("tells reads from actions", () => {
    expect(classify(call("bash", { command: "git status && ls" }))?.read).toBe(true);
    expect(classify(call("bash", { command: "curl -s https://x.com" }))?.read).toBe(true);
    expect(classify(call("bash", { command: "curl -X POST -d a=1 https://x.com" }))?.read).toBe(false);
    expect(classify(call("bash", { command: "npm test" }))?.read).toBe(false);
    expect(classify(call("web_fetch", { url: "https://x.com" }))).toMatchObject({ read: true, step: { kind: "browser", label: "Open x.com" } });
    expect(classify(call("github_list_issues", { repo: "a/b" }))).toMatchObject({ read: true, step: { kind: "app", app: "GitHub", label: "Read from GitHub" } });
    expect(classify(call("slack_send_message", { channel: "c", text: "hi" }))).toMatchObject({ read: false, step: { kind: "app", app: "Slack" } });
  });
  it("maps write, edit, delegation and media", () => {
    expect(classify(call("write", { path: "a/notes.md", content: "x" }))?.step).toMatchObject({ kind: "file", label: "Write notes.md" });
    expect(classify(call("edit", { path: "a.ts", edits: [{ oldText: "a", newText: "b" }] }))?.step).toMatchObject({ kind: "ai", judgement: true, label: "Edit a.ts" });
    expect(classify(call("subagent", { tasks: [{ agent: "Ada", task: "Review" }] }))?.step).toMatchObject({ kind: "delegate", label: "Ask Ada" });
    expect(classify(call("generate_image", { prompt: "a cat" }))?.step).toMatchObject({ kind: "ai", label: "Make an image" });
  });
  it("folds failed tries into the step that worked and counts actions", () => {
    const events = turnEvents("go", [
      { name: "bash", args: { command: "npm tset" }, error: true },
      { name: "bash", args: { command: "npm test" } },
      { name: "read", args: { path: "x" } },
      { name: "write", args: { path: "out.md", content: "y" } },
    ]);
    const steps = runSteps(toolCalls(events));
    expect(steps.map((item) => item.tries)).toEqual([2, 1]);
    expect(actionCount(steps)).toBe(2);
  });
});
