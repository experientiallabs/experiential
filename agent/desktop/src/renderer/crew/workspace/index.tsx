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
import { placeCount, togglePlacesRail } from "../places/index.js";
import { openWorkspace, useWorkspaceOpen } from "./store.js";
import { openProfileTab, profileTabs } from "../slots/profile-tabs.js";
import { openWorkFor, WorkView } from "./WorkView.js";
import { unlock } from "../discovery/store.js";
import { WORKSPACE_GATES } from "../discovery/gates.js";
import { willOpenPage } from "../features/navigation/history.js";

export { closeWorkspace, closeWorkView, openWorkspace, useWorkspaceOpen, useWorkspacePageOpen } from "./store.js";
export { PageShell, useChatArea, type ChatArea } from "./PageShell.js";

function WorkspaceOverlay({ view }: { view: CrewView }) {
  return useWorkspaceOpen() ? <WorkspacePage view={view} /> : null;
}

overlays.register({ id: "workspace", order: 5, render: (view) => <WorkspaceOverlay key="workspace" view={view} /> });
overlays.register({ id: "work-view", order: 6, render: (view) => <WorkView key="work-view" view={view} /> });
paletteCommands.register({ id: "workspace", order: 10, label: () => t("ui.workspace"), run: () => openWorkspace() });

/** Every Workspace entry is also a palette command (the skill finder already has its own). */
let registered = false;
export function registerWorkspaceCommands(): void {
  if (registered) return;
  registered = true;
  for (const entry of workspaceEntries.entries()) {
    // The skill finder and the team map have their own commands.
    if (entry.id === "skills" || entry.id === "team-map") continue;
    // Cmd+K reaches every page; opening one the person had not reached keeps it in the Workspace from now on.
    paletteCommands.register({ id: `workspace-${entry.id}`, order: 30, label: () => entry.label(), run: (view) => { const gate = WORKSPACE_GATES[entry.id]; if (gate) unlock(gate); willOpenPage(() => entry.open(view)); entry.open(view); } });
  }
  // The open bot's or channel's work views ("Open Board for Nova") and settings pages ("Nova settings: Voice").
  const nameOf = (view: CrewView) => view.bot?.name ?? view.channel?.name ?? "";
  const applies = (view: CrewView, kinds: readonly string[]) => !view.selected || !kinds.includes(view.selected.kind) || !nameOf(view);
  for (const entry of profileTabs.entries()) {
    if (entry.place === "work") paletteCommands.register({ id: `work-${entry.id}`, order: 35, label: (view) => t("shellui.work.command", { page: entry.label, name: nameOf(view) }),
      hidden: (view) => applies(view, entry.appliesTo), run: (view) => openWorkFor(entry, { chat: view.selected!, bot: view.bot, channel: view.channel, view }) });
    if (entry.place === "settings") paletteCommands.register({ id: `settings-page-${entry.id}`, order: 36, label: (view) => t("shellui.settings.command", { section: entry.label, name: nameOf(view) }),
      hidden: (view) => applies(view, entry.appliesTo), run: () => openProfileTab(entry.id) });
  }
}

// Showing or hiding the rail means nothing with one place: the rail appears with the second.
paletteCommands.register({ id: "places-rail", order: 90, label: () => t("shellui.places.label"), hidden: () => placeCount() < 2, run: () => togglePlacesRail() });
