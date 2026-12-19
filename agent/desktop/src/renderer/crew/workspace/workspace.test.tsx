// @vitest-environment happy-dom
import { afterEach, expect, it, vi } from "vitest";
import { act } from "react";
import { click, mount } from "../../ui/test-helpers.js";
import { paletteCommands } from "../slots/palette.js";
import { workspaceEntries } from "../slots/workspace.js";
import type { CrewView } from "../slots/types.js";
import { WorkspacePage } from "./WorkspacePage.js";
import { closeWorkspace, openWorkspace, registerWorkspaceCommands, useWorkspaceOpen } from "./index.js";

afterEach(() => { for (const id of ["test-board", "test-hidden"]) workspaceEntries.unregister(id); closeWorkspace(); document.body.innerHTML = ""; });
const view = { selected: null } as unknown as CrewView;

it("lists every visible entry with its count, opens one and closes itself", () => {
  const open = vi.fn();
  workspaceEntries.register({ id: "test-board", label: () => "Test board", description: () => "Cards", icon: null, useCount: () => 2, useDetail: () => "3 open cards", open });
  workspaceEntries.register({ id: "test-hidden", label: () => "Hidden", description: () => "", icon: null, useHidden: () => true, open: vi.fn() });
  const layout = document.createElement("div");
  layout.className = "app-layout";
  layout.append(document.createElement("main"));
  document.body.append(layout);
  function Probe() { return useWorkspaceOpen() ? <WorkspacePage view={view} /> : null; }
  const { container } = mount(<Probe />);
  act(() => openWorkspace());
  const entry = container.querySelector<HTMLButtonElement>('[aria-label="Test board"]');
  expect(entry?.getAttribute("aria-description")).toBe("2");
  expect(container.textContent).not.toContain("Hidden");
  // A live line replaces the description when there is one.
  expect(entry?.textContent).toContain("3 open cards");
  click(entry);
  expect(open).toHaveBeenCalledWith(view);
  expect(container.querySelector(".crew-workspace")).toBeNull();
});

it("makes each entry a palette command once", () => {
  workspaceEntries.register({ id: "test-board", label: () => "Test board", description: () => "Cards", icon: null, open: vi.fn() });
  registerWorkspaceCommands();
  registerWorkspaceCommands();
  expect(paletteCommands.entries().filter((entry) => entry.id === "workspace-test-board")).toHaveLength(1);
});
