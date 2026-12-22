import { readAdvanced } from "../../components/SettingsDialog.js";
import { discoveryNow, exposed, type DiscoveryView, type FeatureId } from "./store.js";

/** Workspace pages and the surface each waits for; a page not named here always shows. */
export const WORKSPACE_GATES: Readonly<Record<string, FeatureId>> = {
  board: "board", problems: "problems", automations: "automations", workflows: "workflows", files: "files",
  meetings: "meetings", skills: "skills", apps: "apps", plugins: "plugins", "team-map": "departments",
};
/** Items of the sidebar's "+" menu that wait for a surface (New channel is the menu's own). */
export const NEW_ITEM_GATES: Readonly<Record<string, FeatureId>> = { department: "departments", automation: "first-reply", "team-map": "departments" };

/** Whether a Workspace page shows; pages with something in them always do (their count or live line). */
export function workspaceEntryShows(view: DiscoveryView | null, entryId: string, hasContent = false): boolean {
  const gate = WORKSPACE_GATES[entryId];
  return !gate || hasContent || exposed(view, gate);
}
/** The sidebar's Workspace row: once any gated page was reached (Templates alone is reachable from "+"). */
export function workspaceRowShows(view: DiscoveryView | null): boolean {
  return !!view && (view.showAll || Object.values(WORKSPACE_GATES).some((id) => !!view.unlocked[id]));
}
export function newItemShows(view: DiscoveryView | null, itemId: string): boolean {
  const gate = NEW_ITEM_GATES[itemId];
  return !gate || exposed(view, gate);
}
/** Expert controls (security reports, the command allowlist, the inspector): Advanced mode, or an install that shows everything. */
export function technicalNow(): boolean {
  return readAdvanced() || discoveryNow()?.hintsOff === true;
}
