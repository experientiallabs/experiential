/**
 * The Automations client: one shared snapshot (loaded once, reloaded on the host's "changed"
 * event and when a next run comes due), the page's open/filter state, and the notes for the shared toast.
 */
import { useEffect, useSyncExternalStore } from "react";
import type { DesktopEvent } from "../../../shared.js";
import type { CrewChat } from "../../../crew-types.js";
import { AUTOMATIONS_FEATURE, AUTOMATION_EVENTS, type AutomationsApi, type AutomationsSnapshot } from "../../../main/crew/automations/types.js";
import { t } from "../locales/use-locale.js";
import { useToast as useUiToast } from "../../ui/index.js";
import { crewFeature } from "../view.js";
import { problemText } from "./logic.js";

export const api = crewFeature<AutomationsApi>(AUTOMATIONS_FEATURE);

/** A tiny observable value for module-level state. */
function observable<T>(initial: T) {
  let value = initial;
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set(next: T | ((current: T) => T)) {
      value = typeof next === "function" ? (next as (current: T) => T)(value) : next;
      for (const listener of listeners) listener();
    },
    subscribe(listener: () => void) { listeners.add(listener); return () => { listeners.delete(listener); }; },
  };
}

export interface SnapshotState { snapshot: AutomationsSnapshot | null; loading: boolean; error: string | null; now: number }
const data = observable<SnapshotState>({ snapshot: null, loading: true, error: null, now: Date.now() });
let users = 0;
let inFlight: Promise<void> | null = null;
let again = false;
let stopEvents: (() => void) | null = null;
let ticker: ReturnType<typeof setInterval> | null = null;

/** Rereads the snapshot; calls while one is in flight coalesce into one more read. */
export function reload(): Promise<void> {
  if (inFlight) { again = true; return inFlight; }
  // Lists the host leaves out read as empty, so one missing field never takes down the window.
  inFlight = api.snapshot().then((snapshot) => data.set({ snapshot: { ...snapshot, goals: snapshot.goals ?? [], appEvents: snapshot.appEvents ?? [], reclaim: snapshot.reclaim ?? null },
    loading: false, error: null, now: Date.now() }),
    (error) => data.set((current) => ({ ...current, loading: false, error: problemText(error) })))
    .finally(() => { inFlight = null; if (again) { again = false; void reload(); } });
  return inFlight;
}

function start() {
  void reload();
  stopEvents = window.desktop.onEvent((event: DesktopEvent) => {
    if (event.type === "crew-feature" && event.feature === AUTOMATIONS_FEATURE && event.name === AUTOMATION_EVENTS.changed) void reload();
  });
  // Relative times ("in 5 minutes", "today") move on their own; a next run that came due is reread.
  ticker = setInterval(() => {
    const now = Date.now();
    data.set((current) => ({ ...current, now }));
    if (data.get().snapshot?.automations.some((entry) => entry.enabled && entry.nextAt !== null && entry.nextAt <= now)) void reload();
  }, 30_000);
}
function subscribe(listener: () => void) {
  const stop = data.subscribe(listener);
  users += 1;
  if (users === 1) start();
  return () => {
    stop();
    users -= 1;
    if (users === 0) { stopEvents?.(); stopEvents = null; if (ticker) clearInterval(ticker); ticker = null; }
  };
}

/** The shared snapshot. Every card and the page read the same one. */
export function useAutomations(): SnapshotState & { reload: () => Promise<void> } {
  const state = useSyncExternalStore(subscribe, data.get, data.get);
  return { ...state, reload };
}

/** Runs a host action, rereads the snapshot, and turns a failure into its message. */
export async function act<T>(action: () => Promise<T>): Promise<T> {
  try { return await action(); } catch (error) { throw new Error(problemText(error)); } finally { void reload(); }
}

export type PageView = "list" | "calendar" | "runs";
export type Editing =
  | { kind: "new"; chat?: CrewChat; text?: string }
  | { kind: "editor"; id: string | null; preset?: { chat?: CrewChat; at?: number; kind?: "schedule" | "webhook" | "app" } }
  | null;
export interface PageState {
  open: boolean;
  view: PageView;
  /** A bot or channel (a channel keeps its members' automations too). */
  filter: CrewChat | null;
  /** GP-19: only the automations of this department's bots. */
  department: string | null;
  query: string;
  grouped: boolean;
  /** The automation in the side panel. */
  panel: string | null;
  editing: Editing;
  /** The runs view shows only this automation's runs. */
  runsOf: string | null;
  /** Ids "Pause all" turned off, so "Resume all" turns back on only those. */
  pausedByAll: string[];
}
const closed: PageState = { open: false, view: "list", filter: null, department: null, query: "", grouped: false, panel: null, editing: null, runsOf: null, pausedByAll: [] };
export const page = observable<PageState>(closed);
export function usePage(): PageState { return useSyncExternalStore(page.subscribe, page.get, page.get); }
export function openPage(change: Partial<PageState> = {}) { page.set((current) => ({ ...current, open: true, ...change })); }
/**
 * Opens the Automations page on its list, optionally filtered to one bot or channel. The entry point
 * for any surface that offers Automations (a Workspace menu, the command palette, a chat menu).
 */
export function openAutomations(chat?: CrewChat | null) { openPage({ filter: chat ?? null, panel: null, editing: null, view: "list" }); }
export function closePage() { page.set((current) => ({ ...current, open: false, panel: null, editing: null })); }
export function setPage(change: Partial<PageState>) { page.set((current) => ({ ...current, ...change })); }
/** A hand toggle takes an automation out of what "Resume all" turns back on. */
export function forgetPausedByAll(id: string) { page.set((current) => ({ ...current, pausedByAll: current.pausedByAll.filter((entry) => entry !== id) })); }

/** Whether run cards show in the transcript (the header's activity menu). */
export const runCards = observable(true);
export function useRunCards(): boolean { return useSyncExternalStore(runCards.subscribe, runCards.get, runCards.get); }

/** Notes waiting for the shared toast (the page's code runs outside React; `useToastBridge` hands them on). */
const toasts = observable<{ text: string; undo?: () => Promise<unknown> }[]>([]);
/** Shows a short note with an optional Undo, through the app's one toast. */
export function showToast(text: string, undo?: () => Promise<unknown>) { toasts.set((current) => [...current, { text, undo }]); }
/** Mounted once (the overlay): passes queued notes to `useToast().push`; an Undo says when it is done. */
export function useToastBridge() {
  const { push } = useUiToast();
  useEffect(() => {
    const flush = () => {
      const queued = toasts.get();
      if (!queued.length) return;
      toasts.set([]);
      for (const note of queued) push(note.text, note.undo ? { undo: () => note.undo!().then(() => { push(t("automations.card.undone")); }, (error) => { push(problemText(error)); }) } : {});
    };
    flush();
    return toasts.subscribe(flush);
  }, [push]);
}

/** Deletes an automation and offers Undo. */
export async function removeWithUndo(id: string, name: string): Promise<void> {
  const token = await act(() => api.remove(id));
  if (page.get().panel === id) setPage({ panel: null });
  showToast(t("automations.surfaces.deletedToast", { name }), () => act(() => api.undo(token)));
}

/** Keeps a value fresh while mounted, e.g. a webhook's calls. */
export function useOnChanged(listener: () => void, deps: readonly unknown[]) {
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { listener(); return window.desktop.onEvent((event: DesktopEvent) => {
    if (event.type === "crew-feature" && event.feature === AUTOMATIONS_FEATURE && event.name === AUTOMATION_EVENTS.changed) listener();
  }); }, deps);
}
