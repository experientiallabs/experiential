import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { CrewBot, CrewChat, Turn } from "../../../../shared.js";
import { PutBack } from "../ending/PutBack.js";
import { restorable, resultLine, turnWroteFiles } from "../ending/put-back.js";
import { ActivityPanel } from "./ActivityPanel.js";
import { done, end, events, run, tool } from "./fixtures.js";
import { activityGroups, filterCounts, matches, stepKind } from "./panel-model.js";
import { PresenceLine } from "./PresenceLine.js";
import { botFields } from "../../../../crew-bot.fixture.js";

const at = (id: string, index: number, ...bodies: Parameters<typeof events>[0]): Turn => ({ id, index, events: events(bodies, 1_000_000 + index * 100_000) });
const first = at("r1", 0, run("Fix the build"), tool("1", "bash", { command: "npm test" }), done("1", "bash", "1 failed", true),
  tool("2", "edit", { path: "src/app.ts" }), done("2", "edit"), end("complete"));
const second = at("r2", 1, run("Look it up"), tool("3", "web_search", { query: "vitest" }), done("3", "web_search"),
  tool("4", "subagent", { tasks: [] }), tool("5", "todo_write", {}));

describe("activity filters", () => {
  it("sorts tools into kinds", () => {
    expect(stepKind("bash")).toBe("commands");
    expect(stepKind("edit")).toBe("files");
    expect(stepKind("web_fetch")).toBe("web");
    expect(stepKind("subagent")).toBe("teammates");
    expect(stepKind("todo_write")).toBeNull();
  });
  it("groups steps by turn, newest first, and filters them", () => {
    const all = activityGroups([first, second], "all");
    expect(all.map((group) => group.turnId)).toEqual(["r2", "r1"]);
    expect(all[0]!.running).toBe(true);
    expect(all[0]!.steps.map((step) => step.id)).toEqual(["5", "4", "3"]);
    expect(all[1]!.steps.map((step) => step.id)).toEqual(["2", "1"]);
    expect(activityGroups([first, second], "failed").flatMap((group) => group.steps.map((step) => step.id))).toEqual(["1"]);
    expect(activityGroups([first, second], "teammates").map((group) => group.turnId)).toEqual(["r2"]);
    expect(filterCounts([first, second])).toEqual({ all: 5, commands: 1, files: 1, web: 1, teammates: 1, failed: 1 });
    expect(matches(all[1]!.steps[1]!, "commands")).toBe(true);
  });
  it("renders the panel with its filters and steps", () => {
    const html = renderToStaticMarkup(<ActivityPanel conversationId="c" turns={[first, second]} close={() => {}} />);
    expect(html).toContain("aria-label=\"Activity\"");
    expect(html).toContain("5 steps");
    expect(html).toMatch(/aria-checked="true"[^>]*>All</);
    expect(html).toContain("Fix the build");
    expect(html).toContain("Edited src/app.ts");
    expect(html).toContain("Searched the web for");
    expect(html.indexOf("Look it up")).toBeLessThan(html.indexOf("Fix the build"));
    expect(renderToStaticMarkup(<ActivityPanel conversationId="c" turns={[]} close={() => {}} />)).toContain("No steps yet.");
  });
});

describe("put back", () => {
  it("asks the host only about finished turns that wrote files", () => {
    expect(turnWroteFiles(first)).toBe(true);
    expect(turnWroteFiles(second)).toBe(false);
    expect(turnWroteFiles(at("r3", 2, run(), tool("1", "write", { path: "a" })))).toBe(false);
  });
  it("counts restorable files and words the result", () => {
    expect(restorable({ runId: "r", commands: [], state: "changed", files: [
      { path: "a", existed: true, bytes: 1, changed: true }, { path: "b", existed: true, bytes: 1, changed: false },
      { path: "c", existed: true, bytes: 1, changed: true, gap: "too-large" }] })).toBe(1);
    expect(resultLine({ restored: ["a"], deleted: ["b"], skipped: [] }, false)).toBe("Files put back.");
    expect(resultLine({ restored: ["a"], deleted: [], skipped: [{ path: "big.bin", reason: "x" }] }, true)).toBe("Files brought back. Left as they are: big.bin.");
  });
  it("renders nothing before the host answers", () => {
    expect(renderToStaticMarkup(<PutBack chat={{ kind: "bot", id: "b" }} conversationId="c" turn={first} working={false} />)).toBe("");
  });
});

describe("first-reply rescue", () => {
  const nova: CrewBot = { id: "n", name: "Nova", role: "", personality: "", model: "m1", color: "green", avatar: { kind: "initial" },
    pinned: false, hidden: false, unread: false, conversationId: "c", createdAt: 0, ...botFields(), extensions: {} };
  const chat: CrewChat = { kind: "bot", id: "n" };
  const silent = at("r", 0, run("Hello"));
  it("offers another model when the turn has no first token", () => {
    const html = renderToStaticMarkup(<PresenceLine turn={silent} speaker={nova} running queuedCount={0} chat={chat} models={[{ id: "m1" }, { id: "m2" }]} />);
    expect(html).toContain("Nova hasn&#x27;t heard back from m1 yet.");
    expect(html).toContain("Switch model");
    expect(html).toContain("Keep waiting");
  });
  it("stays quiet once a token arrives, or without a chat", () => {
    expect(renderToStaticMarkup(<PresenceLine turn={at("r", 0, run(), tool("1", "read"))} speaker={nova} running queuedCount={0} chat={chat} models={[]} />)).not.toContain("heard back");
    expect(renderToStaticMarkup(<PresenceLine turn={silent} speaker={nova} running queuedCount={0} />)).not.toContain("heard back");
  });
});
