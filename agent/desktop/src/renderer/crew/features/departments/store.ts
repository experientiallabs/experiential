import { useSyncExternalStore } from "react";
import { DEPARTMENTS_FEATURE, type Department, type DepartmentsApi } from "../../../../crew-departments.js";
import type { CrewBot } from "../../../../shared.js";
import { crewFeature } from "../../view.js";
import { t } from "../../locales/use-locale.js";

export const api = crewFeature<DepartmentsApi>(DEPARTMENTS_FEATURE);
/** Errors from the host arrive wrapped by Electron's invoke; show only the message. */
export const message = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** What the departments feature has open: one dialog at a time, and the team map. */
export type DepartmentDialog =
  | { kind: "create"; botIds?: string[] }
  | { kind: "members"; id: string }
  | { kind: "instructions"; id: string }
  | { kind: "defaults"; id: string }
  | { kind: "rename"; id: string }
  | { kind: "delete"; id: string }
  | { kind: "move-bot"; botId: string }
  | { kind: "also-leads"; botId: string }
  | { kind: "confirm-move"; botId: string; to: string }
  | { kind: "new-bot"; id: string }
  | { kind: "coordination" }
  | { kind: "template"; id: string }
  | { kind: "bulk"; id: string }
  | { kind: "memory"; id: string };

/** `renaming`: the department whose sidebar header shows its name field. */
interface Snapshot { list: Department[]; loaded: boolean; dialog: DepartmentDialog | null; map: boolean; problem: string | null; renaming: string | null }
let snapshot: Snapshot = { list: [], loaded: false, dialog: null, map: false, problem: null, renaming: null };
const listeners = new Set<() => void>();
let listening = false;

function set(change: Partial<Snapshot>): void {
  snapshot = { ...snapshot, ...change };
  for (const listener of listeners) listener();
}
/** Rereads the departments from the host. */
export function reload(): Promise<void> {
  return api.list().then((list) => set({ list, loaded: true, problem: null }), (error) => set({ problem: message(error) }));
}
function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  if (!listening) {
    listening = true;
    void reload();
    // The host emits "changed" after every saved change; a removed bot changes the roster too.
    window.desktop.onEvent((event) => {
      if ((event.type === "crew-feature" && event.feature === DEPARTMENTS_FEATURE && event.name === "changed") || event.type === "crew-roster") void reload();
    });
  }
  return () => listeners.delete(listener);
}
export function useDepartments(): Snapshot { return useSyncExternalStore(subscribe, () => snapshot); }
/** The latest list, for code outside React (menu items deciding whether to show). */
export const current = () => snapshot;
export const openDialog = (dialog: DepartmentDialog | null) => set({ dialog });
export const setMap = (map: boolean) => set({ map });
/** Opens the team map over the window (the palette and a bot-group menu call this). */
export const openTeamMap = () => setMap(true);
export const setRenaming = (renaming: string | null) => set({ renaming });
export const setProblem = (problem: string | null) => set({ problem });

/** Runs a host action and reports its failure in the window's error strip. */
export async function act<T>(action: () => Promise<T>, report: (problem: string) => void): Promise<T | undefined> {
  try { return await action(); } catch (error) { report(message(error)); return undefined; }
}

export const departmentOf = (list: readonly Department[], botId: string) => list.find((entry) => entry.botIds.includes(botId));
/** A department's bots in their arranged order, chief first. */
export function membersOf(department: Department, bots: readonly CrewBot[]): CrewBot[] {
  const ids = department.chiefId ? [department.chiefId, ...department.botIds.filter((id) => id !== department.chiefId)] : department.botIds;
  return ids.flatMap((id) => bots.filter((bot) => bot.id === id));
}

/** Opens an auto group chat ("everyone" or a department id) and selects it. */
export async function openGroupChat(key: string, view: { refresh(): Promise<void>; select(chat: { kind: "channel"; id: string }): void; report(problem: string): void }): Promise<void> {
  const result = await act(() => api.openGroup(key), view.report);
  if (!result) return;
  await view.refresh();
  view.select({ kind: "channel", id: result.channelId });
  setMap(false);
  if (result.left) view.report(t("teams.dept.leftOut", { count: result.left }));
}

/** "New department", or "New department 2" (3, ...) when that name is taken. */
export function unusedName(list: readonly Department[], base: string): string {
  const taken = new Set(list.map((entry) => entry.name.trim().toLocaleLowerCase()));
  if (!taken.has(base.toLocaleLowerCase())) return base;
  for (let count = 2; ; count++) if (!taken.has(`${base} ${count}`.toLocaleLowerCase())) return `${base} ${count}`;
}
