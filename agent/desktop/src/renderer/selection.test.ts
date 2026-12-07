import { expect, it } from "vitest";
import type { Conversation, DesktopState } from "../shared.js";
import { reconcileSelection } from "./selection.js";

it("reconciles successive thread changes against the current list, keeping selection in the project", () => {
  const thread = (id: string, workspace: string): Conversation => ({ id, workspace, title: id, runs: [], updatedAt: 0 });
  const state: DesktopState = { projects: ["a", "b"], conversations: [thread("c", "b"), thread("a", "a"), thread("b", "a")],
    account: null, active: null, connected: false, models: [], promotionStatus: "ready", problem: null };
  const first = reconcileSelection({ state, selection: "a" }, { ...state, conversations: state.conversations.map((t) => ({ ...t, archived: t.id === "a" })) });
  expect(first.selection).toBe("b");
  const second = reconcileSelection(first, { ...first.state, conversations: first.state.conversations.filter((t) => t.id !== "b") });
  expect(second.selection).toBe("c");
  expect(reconcileSelection(second, { ...second.state, conversations: second.state.conversations.filter((t) => t.id !== "c") }).selection).toBeNull();
  for (const project of ["a", null]) {
    expect(reconcileSelection({ state, selection: { project } }, state).selection).toEqual({ project });
  }
});
