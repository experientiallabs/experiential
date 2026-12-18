/**
 * The saved-workflows client: the typed host API, the shared list (reloaded on the host's
 * "changed" event), the setting, the page's open state, the toast, saves remembered per run, and
 * the save offer's rest after repeated closes.
 */
import { useEffect, useState, useSyncExternalStore } from "react";
import type { DesktopEvent } from "../../../shared.js";
import { WORKFLOWS_FEATURE, type RunRecord, type WorkflowSummary, type WorkflowsApi } from "../../../main/crew/workflows/types.js";
import { crewFeature } from "../view.js";

export const api = crewFeature<WorkflowsApi>(WORKFLOWS_FEATURE);

/** An IPC error's own message, without Electron's prefix. */
export const problemText = (error: unknown): string =>
  (error instanceof Error ? error.message : String(error)).replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

function observable<T>(initial: T) {
  let value = initial;
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set(next: T) { value = next; for (const listener of listeners) listener(); },
    subscribe(listener: () => void) { listeners.add(listener); return () => { listeners.delete(listener); }; },
  };
}
const use = <T,>(store: ReturnType<typeof observable<T>>) => useSyncExternalStore(store.subscribe, store.get, store.get);

/** Every host event of this feature, once for the whole window. */
const hostEvents = new Set<(name: string, payload: unknown) => void>();
let listening = false;
function onHost(listener: (name: string, payload: unknown) => void): () => void {
  if (!listening && typeof window !== "undefined" && window.desktop) {
    listening = true;
    window.desktop.onEvent((event: DesktopEvent) => {
      if (event.type === "crew-feature" && event.feature === WORKFLOWS_FEATURE) for (const each of hostEvents) each(event.name, event.payload);
    });
  }
  hostEvents.add(listener);
  return () => { hostEvents.delete(listener); };
}

export interface ListState { list: WorkflowSummary[] | null; error: string | null; offer: boolean }
const listState = observable<ListState>({ list: null, error: null, offer: true });
let loading: Promise<void> | null = null;
export function reload(): Promise<void> {
  loading ??= Promise.all([api.list(), api.settings()])
    .then(([list, settings]) => listState.set({ list, error: null, offer: settings.offer }),
      (error) => listState.set({ ...listState.get(), error: problemText(error) }))
    .finally(() => { loading = null; });
  return loading;
}
let started = false;
/** The saved workflows and the setting, shared by every view and kept current. */
export function useWorkflows(): ListState & { reload: () => Promise<void> } {
  const state = use(listState);
  useEffect(() => {
    if (started) return;
    started = true;
    void reload();
    onHost((name) => { if (name === "changed") void reload(); });
  }, []);
  return { ...state, reload };
}

/** A run, kept current by the host's "run" events. */
export function useRun(token: string | null): RunRecord | null {
  const [run, setRun] = useState<RunRecord | null>(null);
  useEffect(() => {
    if (!token) return;
    let live = true;
    void api.run(token).then((value) => { if (live) setRun(value); }, () => undefined);
    const stop = onHost((name, payload) => {
      if (name === "run" && (payload as RunRecord | null)?.token === token) setRun(payload as RunRecord);
    });
    return () => { live = false; stop(); };
  }, [token]);
  return run;
}

/** The saved-workflows page: closed, or open (optionally with one workflow's run form). */
export const page = observable<{ open: boolean; run?: string }>({ open: false });
export const usePage = () => use(page);
export const openPage = (run?: string) => page.set({ open: true, ...(run ? { run } : {}) });
export const closePage = () => page.set({ open: false });

/** One short notice with an optional Undo, at the bottom of the window for 6 seconds. */
export interface Toast { text: string; undo?: string; id: number }
const toastState = observable<Toast | null>(null);
let toastTimer: ReturnType<typeof setTimeout> | undefined;
export function showToast(text: string, undo?: string): void {
  clearTimeout(toastTimer);
  const toast = { text, ...(undo ? { undo } : {}), id: Date.now() };
  toastState.set(toast);
  toastTimer = setTimeout(() => { if (toastState.get()?.id === toast.id) toastState.set(null); }, 6_000);
}
export const hideToast = () => toastState.set(null);
export const useToast = () => use(toastState);

/** Saves made from the chat card, by conversation and run, so a chat switch keeps the saved state. */
export interface SavedRun { name: string; undo: string; undone?: boolean }
const saved = new Map<string, SavedRun>();
export const savedRun = (key: string) => saved.get(key);
export const rememberSave = (key: string, value: SavedRun) => { saved.set(key, value); };

const CLOSES = "crew.workflows.closes";
const CLOSE_LIMIT = 3;
const REST_MS = 24 * 3_600_000;
interface Closes { count: number; at: number }
function readCloses(): Closes {
  try {
    const value = JSON.parse(localStorage.getItem(CLOSES) ?? "null") as Closes | null;
    return value && typeof value.count === "number" && typeof value.at === "number" ? value : { count: 0, at: 0 };
  } catch { return { count: 0, at: 0 }; }
}
/** The offer rests for a day after three closes in a row. */
export function offerResting(now = Date.now()): boolean {
  const closes = readCloses();
  return closes.count >= CLOSE_LIMIT && now - closes.at < REST_MS;
}
export function countClose(now = Date.now()): void {
  const closes = readCloses();
  const count = closes.count >= CLOSE_LIMIT && now - closes.at >= REST_MS ? 1 : closes.count + 1;
  try { localStorage.setItem(CLOSES, JSON.stringify({ count, at: now })); } catch { /* storage off: the offer keeps showing */ }
}
export function resetCloses(): void {
  try { localStorage.removeItem(CLOSES); } catch { /* nothing to reset */ }
}
