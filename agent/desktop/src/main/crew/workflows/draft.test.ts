import { describe, expect, it } from "vitest";
import { buildDraft, localSummary, withDependents, workflowFrom } from "./draft.js";
import { turnEvents } from "./testing.js";

const people = { botId: "b1", botName: "Ada", bots: [{ name: "Ada", role: "Lead" }, { name: "Lin", role: "Researcher" }] };

describe("drafts", () => {
  const events = turnEvents('Summarize https://example.com/post into "weekly notes" and tell Lin', [
    { name: "web_fetch", args: { url: "https://example.com/post" }, output: "page text" },
    { name: "write", args: { path: "weekly notes", content: "summary" } },
    { name: "bash", args: { command: "wc -l 'weekly notes' && cp 'weekly notes' backup.md" } },
    { name: "subagent", args: { tasks: [{ agent: "Lin", task: "Read weekly notes" }] } },
  ], "All done: notes written.");

  it("finds steps, inputs from the ask, needs and the outcome", () => {
    const draft = buildDraft(events, people);
    expect(draft.steps.map((item) => item.step.kind)).toEqual(["browser", "file", "shell", "delegate"]);
    expect(draft.inputs.map((input) => input.name)).toEqual(["url", "weekly_notes"]);
    expect(draft.steps[0]!.step).toMatchObject({ url: { $arg: "url" } });
    expect(draft.steps[2]!.step).toMatchObject({ command: 'wc -l "${weekly_notes}" && cp "${weekly_notes}" backup.md' });
    expect(draft.steps[3]!.who).toEqual([{ name: "Lin", role: "Researcher" }]);
    expect(draft.outcome).toBe("All done: notes written.");
    expect(draft.worth).toBe(true);
    expect(draft.madeBy).toEqual({ botId: "b1", name: "Ada" });
  });
  it("is not worth saving with fewer than two actions", () => {
    expect(buildDraft(turnEvents("look", [{ name: "web_fetch", args: { url: "https://x.com" } }, { name: "bash", args: { command: "npm test" } }]), people).worth).toBe(false);
  });
  it("saves the kept steps renumbered, dropping dependents of skipped ones", () => {
    const draft = buildDraft(turnEvents("Do it", [
      { name: "write", args: { path: "plan.md", content: "a" } },
      { name: "bash", args: { command: "cat plan.md | wc -l && touch done" } },
      { name: "bash", args: { command: "npm publish" } },
    ]), people);
    expect(draft.steps[1]!.needs).toEqual(["s1"]);
    expect([...withDependents(draft.steps, ["s1"])]).toEqual(["s1", "s2"]);
    const workflow = workflowFrom({ draft, skip: ["s1"], summary: "Publish", name: "Publish Now" });
    expect(workflow.name).toBe("publish-now");
    expect(workflow.steps).toEqual([expect.objectContaining({ id: "s1", command: "npm publish" })]);
    expect(() => workflowFrom({ draft, skip: ["s1", "s3"] })).toThrow(/nothing to save/);
  });
  it("renames inputs and scrubs secrets on save", () => {
    const draft = buildDraft(turnEvents('Post "hello" with key sk-abcdefghijklmnopqrstuv', [
      { name: "slack_send_message", args: { text: "hello" } },
      { name: "bash", args: { command: "curl -d 'x=1' -H 'Authorization: Bearer abcdefghijklmnop' https://h.com" } },
    ]), people);
    const workflow = workflowFrom({ draft, inputs: [{ name: "greeting", default: "hi" }] });
    expect(workflow.inputs).toEqual([{ name: "greeting", default: "hi" }]);
    expect(workflow.steps[0]).toMatchObject({ args: { text: { $arg: "greeting" } } });
    expect(JSON.stringify(workflow)).not.toContain("abcdefghijklmnop");
  });
  it("keeps time limits from the review and names the workflow after an edited summary", () => {
    const draft = buildDraft(turnEvents("Do it", [{ name: "bash", args: { command: "make" } }, { name: "bash", args: { command: "make ship" } }]), people);
    const workflow = workflowFrom({ draft, summary: "Ship the build", timeouts: { s2: 45 } });
    expect(workflow.name).toBe("ship-the-build");
    expect(workflow.steps.map((step) => step.timeoutSeconds)).toEqual([undefined, 45]);
    expect(() => workflowFrom({ draft, timeouts: { s1: 9_000 } })).toThrow(/5 to 3600/);
  });
  it("summarizes locally", () => {
    expect(localSummary("please check the build. Then post.", [])).toBe("Check the build");
    expect(localSummary("", ["Run tests", "Write notes.md"])).toBe("Run tests, then Write notes.md");
  });
});
