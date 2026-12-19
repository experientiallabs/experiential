/**
 * The Workspace: Board, Problems, Files, Meeting notes, Skills, Automations, Library and the rest live
 * behind one sidebar row and Cmd+K instead of a permanent sidebar section each.
 */
import { overlays } from "../slots/overlays.js";
import { paletteCommands } from "../slots/palette.js";
import { workspaceEntries } from "../slots/workspace.js";
import type { CrewView } from "../slots/types.js";
import { t } from "../locales/use-locale.js";
import { WorkspacePage } from "./WorkspacePage.js";
import { togglePlacesRail } from "../places/index.js";
import { openWorkspace, useWorkspaceOpen } from "./store.js";

export { closeWorkspace, openWorkspace, useWorkspaceOpen } from "./store.js";

function WorkspaceOverlay({ view }: { view: CrewView }) {
  return useWorkspaceOpen() ? <WorkspacePage view={view} /> : null;
}

overlays.register({ id: "workspace", order: 5, render: (view) => <WorkspaceOverlay key="workspace" view={view} /> });
paletteCommands.register({ id: "workspace", order: 10, label: () => t("ui.workspace"), run: () => openWorkspace() });

/** Every Workspace entry is also a palette command (the skill finder already has its own). */
let registered = false;
export function registerWorkspaceCommands(): void {
  if (registered) return;
  registered = true;
  for (const entry of workspaceEntries.entries()) {
    if (entry.id === "skills") continue;
    paletteCommands.register({ id: `workspace-${entry.id}`, order: 30, label: () => entry.label(), run: (view) => entry.open(view) });
  }
}

paletteCommands.register({ id: "places-rail", order: 90, label: () => t("shellui.places.label"), run: () => togglePlacesRail() });
