import { useEffect, useSyncExternalStore } from "react";
import type { CrewChat } from "../../../../shared.js";
import type { LocalAppCard, LocalAppsApi } from "../../../../main/crew-features/localapps.js";
import { crewFeature, useCrewFeatureEvent } from "../../view.js";

export const api = crewFeature<LocalAppsApi>("localapps");

/** Errors from the host arrive wrapped by Electron's invoke; show only the message. */
export const messageOf = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/** The address of one version of a saved app. */
export const versionUrl = (app: Pick<LocalAppCard, "id" | "source">, n: number) => `crew-app://app-${app.id}-v${n}/${app.source.split("/").map(encodeURIComponent).join("/")}`;

/** What the feature shows over the window: a page's live preview beside the chat, or one saved app. */
export type LocalAppsScreen = { kind: "preview"; chat: CrewChat; path: string } | { kind: "app"; id: string };

function externalStore<T>(initial: T) {
  let value = initial;
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set(next: T) { value = next; for (const listener of listeners) listener(); },
    use: () => useSyncExternalStore((listener) => { listeners.add(listener); return () => listeners.delete(listener); }, () => value),
  };
}

const screen = externalStore<LocalAppsScreen | null>(null);
export const openLocalApps = (next: LocalAppsScreen | null) => screen.set(next);
export const useLocalAppsScreen = screen.use;

/** The saved apps, shared by every list; hidden ids wait for their Undo to run out. */
const apps = externalStore<{ list: LocalAppCard[]; loaded: boolean; problem: string }>({ list: [], loaded: false, problem: "" });
const hidden = externalStore<ReadonlySet<string>>(new Set());
let loading: Promise<void> | null = null;
export function reloadApps(): Promise<void> {
  loading ??= api.list().then((list) => apps.set({ list, loaded: true, problem: "" }), (error) => apps.set({ ...apps.get(), loaded: true, problem: messageOf(error) }))
    .finally(() => { loading = null; });
  return loading;
}

export function useSavedApps(): { list: LocalAppCard[]; loaded: boolean; problem: string } {
  const state = apps.use();
  const gone = hidden.use();
  useEffect(() => { if (!state.loaded) void reloadApps(); }, [state.loaded]);
  useCrewFeatureEvent("localapps", "changed", () => { void reloadApps(); });
  return { ...state, list: state.list.filter((app) => !gone.has(app.id)) };
}

/** A removal that can still be undone: the app is hidden at once and removed when the toast ends. */
export interface PendingRemoval { id: string; name: string }
const removal = externalStore<PendingRemoval | null>(null);
export const usePendingRemoval = removal.use;
let timer: ReturnType<typeof setTimeout> | undefined;
async function commitRemoval(): Promise<void> {
  const pending = removal.get();
  clearTimeout(timer);
  if (!pending) return;
  removal.set(null);
  try { await api.remove(pending.id); await reloadApps(); }
  finally { const next = new Set(hidden.get()); next.delete(pending.id); hidden.set(next); }
}
export function removeApp(app: PendingRemoval): void {
  void commitRemoval();
  hidden.set(new Set([...hidden.get(), app.id]));
  removal.set(app);
  timer = setTimeout(() => void commitRemoval(), 6000);
}
export function undoRemoval(): void {
  const pending = removal.get();
  clearTimeout(timer);
  if (!pending) return;
  removal.set(null);
  const next = new Set(hidden.get()); next.delete(pending.id); hidden.set(next);
}
