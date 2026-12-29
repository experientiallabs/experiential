import { expect, it } from "vitest";
import type { Conversation, DesktopState } from "../shared.js";
import { sidebarOrder } from "../conversation-order.js";
import { reconcileSelection } from "./selection.js";

it("places new and nested forks under their visible source and keeps orphans accessible", () => {
  const thread = (id: string, parent?: string): Conversation => ({ id, title: id, workspace: "/notes", runs: [], updatedAt: 0,
    ...(parent ? { forkedFrom: { id: parent, runCount: 0 } } : {}) });
  const rows = [thread("other"), thread("three", "one"), thread("two", "source"), thread("one", "source"), thread("source")];
  expect(sidebarOrder(rows).map((item) => item.id)).toEqual(["other", "source", "two", "one", "three"]);
  expect(sidebarOrder(rows.filter((item) => item.id !== "source")).map((item) => item.id)).toEqual(["other", "two", "one", "three"]);
});

it("reconciles successive thread changes against the current list, keeping selection in the project", () => {
  const thread = (id: string, workspace: string): Conversation => ({ id, workspace, title: id, runs: [], updatedAt: 0 });
  const state: DesktopState = { browserChats: [], projects: ["a", "b"], conversations: [thread("c", "b"), thread("a", "a"), thread("b", "a")],
    account: null, active: [], queued: [], limit: 6, connected: false, models: [], promotionStatus: "ready", problem: null };
  const first = reconcileSelection({ state, selection: "a" }, { ...state, conversations: state.conversations.map((t) => ({ ...t, archived: t.id === "a" })) });
  expect(first.selection).toBe("b");
  const second = reconcileSelection(first, { ...first.state, conversations: first.state.conversations.filter((t) => t.id !== "b") });
  expect(second.selection).toBe("c");
  expect(reconcileSelection(second, { ...second.state, conversations: second.state.conversations.filter((t) => t.id !== "c") }).selection).toBeNull();
  for (const project of ["a", null]) {
    expect(reconcileSelection({ state, selection: { project } }, state).selection).toEqual({ project });
  }
});
