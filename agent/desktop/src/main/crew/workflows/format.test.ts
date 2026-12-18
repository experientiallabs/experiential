import { describe, expect, it } from "vitest";
import { checkWorkflow, slugify, stepLine, uniqueName } from "./format.js";
import { scrubText, scrubValue } from "./scrub.js";
import { timeoutOf } from "./types.js";

const base = { version: 1, name: "ship-it", summary: "Ship it", inputs: [{ name: "branch", default: "main" }], createdAt: 1, updatedAt: 1 };

describe("workflow format", () => {
  it("accepts refs to inputs and earlier steps, and a case path", () => {
    const workflow = checkWorkflow({ ...base, steps: [
      { id: "s1", label: "Test", kind: "shell", command: "npm test -- $branch" },
      { id: "s2", label: "Pick", kind: "decide", question: "Did it pass?", cases: [{ name: "pass", rules: [{ step: "s1", op: "contains", value: "ok" }] }, { name: "fail" }] },
      { id: "s3", label: "Post", kind: "app", app: "Slack", tool: "slack_send_message", args: { text: { $step: "s1" }, channel: { $arg: "branch" } }, when: { decide: "s2", case: "pass" } },
    ] });
    expect(workflow.steps).toHaveLength(3);
  });
  it("refuses refs forward, unknown inputs, unknown cases and too many steps", () => {
    expect(() => checkWorkflow({ ...base, steps: [{ id: "s1", label: "x", kind: "ai", instruction: "x", input: { $step: "s2" } }, { id: "s2", label: "y", kind: "ai", instruction: "y" }] })).toThrow(/does not come before/);
    expect(() => checkWorkflow({ ...base, steps: [{ id: "s1", label: "x", kind: "browser", url: { $arg: "nope" } }] })).toThrow(/input "nope"/);
    expect(() => checkWorkflow({ ...base, steps: [{ id: "s1", label: "d", kind: "decide", question: "q", cases: [{ name: "a" }] }, { id: "s2", label: "x", kind: "ai", instruction: "x", when: { decide: "s1", case: "b" } }] })).toThrow(/case "b"/);
    const steps = Array.from({ length: 41 }, (_, index) => ({ id: `s${index + 1}`, label: "x", kind: "ai", instruction: "x" }));
    expect(() => checkWorkflow({ ...base, steps })).toThrow(/at most 40/);
    expect(() => checkWorkflow({ ...base, name: "Bad Name", steps: [{ id: "s1", label: "x", kind: "ai", instruction: "x" }] })).toThrow(/lowercase/);
  });
  it("marks ai and delegate steps as judgement", () => {
    const workflow = checkWorkflow({ ...base, steps: [{ id: "s1", label: "x", kind: "ai", instruction: "x" }] });
    expect(workflow.steps[0]!.judgement).toBe(true);
  });
  it("checks time limits and program steps", () => {
    expect(() => checkWorkflow({ ...base, steps: [{ id: "s1", label: "x", kind: "shell", command: "a", timeoutSeconds: 4 }] })).toThrow(/5 to 3600/);
    expect(checkWorkflow({ ...base, steps: [{ id: "s1", label: "x", kind: "shell", command: "a", timeoutSeconds: 90 }] }).steps[0]!.timeoutSeconds).toBe(90);
    expect(() => checkWorkflow({ ...base, steps: [{ id: "s1", label: "x", kind: "program", language: "ruby", file: "a.rb", source: "p 1" }] })).toThrow(/bash, python, node/);
    expect(() => checkWorkflow({ ...base, steps: [{ id: "s1", label: "x", kind: "program", language: "node", file: "../a.js", source: "1" }] })).toThrow(/plain file name/);
    expect(stepLine({ id: "s1", label: "", kind: "program", language: "node", file: "a.js", source: "1" })).toBe("Run program a.js");
    expect(timeoutOf({ kind: "app" })).toBe(120);
    expect(timeoutOf({ kind: "ai", judgement: true })).toBeUndefined();
  });
  it("makes names and step lines", () => {
    expect(slugify("Review the PR, then post!")).toBe("review-the-pr-then-post");
    expect(uniqueName("review", new Set(["review", "review-2"]))).toBe("review-3");
    expect(stepLine({ id: "s1", label: "", kind: "shell", command: "curl -s https://www.example.com/a" })).toBe("Fetch example.com");
    expect(stepLine({ id: "s1", label: "", kind: "file", path: "out/notes.md", content: "" })).toBe("Write notes.md");
    expect(stepLine({ id: "s1", label: "", kind: "app", app: "GitHub", tool: "github_list_issues", args: {} })).toBe("Read from GitHub");
    expect(stepLine({ id: "s1", label: "", kind: "delegate", tasks: [{ bot: "Ada", task: "x" }] })).toBe("Ask Ada");
  });
});

describe("secret scrubbing", () => {
  it("hides keys, bearer tokens, private keys and assigned secrets", () => {
    const text = [
      "curl -H 'Authorization: Bearer abcdefghijklmnop123' https://api.x.com",
      "OPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwx",
      "token: ghp_abcdefghijklmnopqrstuvwxyz0123",
      "-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----",
      "password=hunter22 https://bob:secretpw@host.com/x",
    ].join("\n");
    const clean = scrubText(text);
    for (const secret of ["abcdefghijklmnop123", "sk-proj", "ghp_", "MIIabc", "hunter22", "secretpw"]) expect(clean).not.toContain(secret);
    expect(clean).toContain("Bearer [redacted]");
    expect(scrubValue({ a: ["xpl_abcdefghijklmnopqrst"] })).toEqual({ a: ["[redacted]"] });
  });
  it("leaves ordinary text alone", () => {
    expect(scrubText("Run npm test and post the token count")).toBe("Run npm test and post the token count");
  });
});
