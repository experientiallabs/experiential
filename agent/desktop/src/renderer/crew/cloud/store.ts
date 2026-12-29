/**
 * The window's view of cloud sessions, shared by the classic app and Crew: whether the account has
 * them (capabilities), the agents, the model list, and each open session's turns. One module-level
 * store fed by `window.desktop.cloud` and the host's `cloud-*` events; components read it through hooks.
 */
import { useEffect, useRef, useSyncExternalStore } from "react";
import type { CloudAgent, CloudCapabilities, CloudFailure, CloudModel, CloudResult, CloudRunEvent, CloudTurn } from "../../../cloud-types.js";
import { noteKeptOn, steerDelivered } from "./model.js";

/** A cloud call that failed, with the server's code. */
export class CloudError extends Error {
  constructor(readonly failure: CloudFailure) { super(failure.message); this.name = "CloudError"; }
  get code(): string { return this.failure.code; }
}

export async function cloudCall<T>(call: Promise<CloudResult<T>>): Promise<T> {
  let answer: CloudResult<T>;
  try { answer = await call; }
  catch (error) { throw new CloudError({ code: "failed", status: 0, message: (error as Error).message }); }
  if (answer.ok) return answer.value;
  throw new CloudError(answer.error);
}

export interface CloudSessionTurns {
  turns: CloudTurn[];
  hasEarlier: boolean;
  before: string | null;
  loaded: boolean;
  /** The run being streamed for this session and how its stream stands. */
  stream?: { runId: string; state: "live" | "ended" | "failed"; error?: CloudFailure };
  problem?: CloudError;
}

interface Snapshot {
  /** null while unknown (signed out, or the first read has not answered). */
  capabilities: CloudCapabilities | null;
  agents: CloudAgent[];
  models: CloudModel[] | null;
  /** The last model read failed (the create dialog says so instead of loading forever). */
  modelsFailed: boolean;
  /** The last list or capabilities read failed. */
  problem: CloudError | null;
  sessions: Record<string, CloudSessionTurns>;
  /** The agent list was read at least once for this account (an agent missing from it is gone). */
  listed: boolean;
  /** Bumped when something outside the views asks for "New cloud session" (the start screen). */
  createRequests: number;
}

let snapshot: Snapshot = { capabilities: null, agents: [], models: null, modelsFailed: false, problem: null, sessions: {}, createRequests: 0, listed: false };
const listeners = new Set<() => void>();
/** Changes the store, waking its readers only when something actually changed (a re-read that found the same answer wakes nobody). */
const same = (a: unknown, b: unknown): boolean => {
  if (a === b) return true;
  if (a instanceof CloudError || b instanceof CloudError) return a instanceof CloudError && b instanceof CloudError && JSON.stringify(a.failure) === JSON.stringify(b.failure);
  return JSON.stringify(a) === JSON.stringify(b);
};
const set = (change: Partial<Snapshot>) => {
  const keys = Object.keys(change) as (keyof Snapshot)[];
  if (keys.every((key) => key === "sessions" ? change.sessions === snapshot.sessions : same(change[key], snapshot[key]))) return;
  snapshot = { ...snapshot, ...change };
  for (const listener of listeners) listener();
};
const subscribe = (listener: () => void) => { listeners.add(listener); return () => listeners.delete(listener); };

export function cloudSnapshot(): Snapshot { return snapshot; }
export function useCloudStore(): Snapshot { return useSyncExternalStore(subscribe, cloudSnapshot); }
/** Whether cloud sessions show at all: the account has early access (`capabilities.enabled`). */
export function cloudEnabled(): boolean { return snapshot.capabilities?.enabled === true; }
export function useCloudEnabled(): boolean { return useCloudStore().capabilities?.enabled === true; }
/**
 * Whether create actions show: the key may make a cloud agent, or only a card verification stands in
 * the way (they then lead to the verify step). Other refusals hide them; the list still shows.
 */
export function cloudCanCreate(): boolean { const caps = snapshot.capabilities; return cloudEnabled() && (caps?.canCreate === true || caps?.verificationRequired === true); }
export function useCloudCanCreate(): boolean { const caps = useCloudStore().capabilities; return caps?.enabled === true && (caps.canCreate || caps.verificationRequired); }
/** A refusal to show beside the list (the verify step is reached from the create actions instead). */
export function blockedReason(caps: CloudCapabilities | null): string | null {
  return caps?.enabled && !caps.canCreate && !caps.verificationRequired ? caps.createBlockedReason : null;
}
export function agentOf(agentId: string | null | undefined): CloudAgent | undefined {
  return agentId ? snapshot.agents.find((agent) => agent.agentId === agentId) : undefined;
}

function patchSession(agentId: string, change: (current: CloudSessionTurns) => CloudSessionTurns): void {
  const current = snapshot.sessions[agentId] ?? { turns: [], hasEarlier: false, before: null, loaded: false };
  set({ sessions: { ...snapshot.sessions, [agentId]: change(current) } });
}

/** Adds events to their run's turn by seq, so a history read and the live stream never duplicate. */
export function mergeEvents(turns: CloudTurn[], runId: string, events: CloudRunEvent[], prompt?: string): CloudTurn[] {
  const index = turns.findIndex((turn) => turn.run.runId === runId);
  const now = new Date().toISOString();
  const turn: CloudTurn = index >= 0 ? turns[index]! : {
    run: { runId, state: "running", prompt: prompt ?? "", source: null, model: "", startedAt: now, endedAt: null, turns: 0, costCredits: 0, live: true }, events: [] };
  const bySeq = new Map(turn.events.map((event) => [event.seq, event]));
  for (const event of events) bySeq.set(event.seq, event);
  const merged = [...bySeq.values()].sort((a, b) => a.seq - b.seq);
  const end = merged.findLast((event) => event.type === "run_end");
  const next: CloudTurn = { run: { ...turn.run, ...end && end.type === "run_end" ? { state: end.status, live: false } : {} }, events: merged };
  return index >= 0 ? turns.map((entry, at) => at === index ? next : entry) : [...turns, next];
}

let wired = false;
/** Listens to the host's cloud events once per window. */
function wire(): void {
  if (wired || typeof window === "undefined" || !window.desktop?.onEvent) return;
  wired = true;
  window.desktop.onEvent((event) => {
    if (event.type === "cloud-agents") set({ agents: event.agents, listed: true });
    if (event.type === "cloud-events") patchSession(event.agentId, (current) => ({
      ...current, turns: mergeEvents(current.turns, event.runId, event.events), stream: { runId: event.runId, state: "live" } }));
    if (event.type === "cloud-stream") patchSession(event.agentId, (current) => ({
      ...current, stream: { runId: event.runId, state: event.state, ...event.error ? { error: event.error } : {} } }));
    if (event.type === "connection-changed") void loadCloud(true);
  });
}

/** How long after a scheduled run is due the open chat reads the list again (the scheduler's own tick). */
const SCHEDULE_SETTLE_MS = 5_000;

let loading: Promise<void> | null = null;
/** Reads capabilities, then (when enabled) the agents and the models. Signed out reads as unknown. */
export function loadCloud(refresh = false): Promise<void> {
  wire();
  if (loading && !refresh) return loading;
  const pending = (async () => {
    try {
      const capabilities = await cloudCall(window.desktop.cloud.capabilities(refresh));
      set({ capabilities, problem: null });
      if (!capabilities.enabled) { set({ agents: [], models: null }); return; }
      const [agents, models] = await Promise.all([cloudCall(window.desktop.cloud.list()), cloudCall(window.desktop.cloud.models()).catch(() => null)]);
      set({ agents, models: models ?? snapshot.models, modelsFailed: models === null && snapshot.models === null, listed: true });
    } catch (error) {
      const failure = error instanceof CloudError ? error : new CloudError({ code: "failed", status: 0, message: (error as Error).message });
      // Signed out or not on the hosted gateway: nothing to show, nothing to complain about.
      if (failure.code === "not_signed_in" || failure.code === "not_available") set({ capabilities: null, agents: [], problem: null });
      else set({ problem: failure });
    }
  })();
  loading = pending;
  void pending.finally(() => { if (loading === pending) loading = null; });
  return pending;
}

/** Loads cloud state on mount (and again when the connection changes). */
export function useCloudBoot(active = true): void {
  useEffect(() => { if (active) void loadCloud(); }, [active]);
}

/** A session's turns: loads the newest page, then streams its turn in progress from the last seq shown. */
export function useCloudSession(agentId: string | null): CloudSessionTurns | undefined {
  const store = useCloudStore();
  useEffect(() => { if (agentId) void openSession(agentId); }, [agentId]);
  const agent = store.agents.find((entry) => entry.agentId === agentId);
  const session = agentId ? store.sessions[agentId] : undefined;
  const activeRunId = agent?.activeRunId ?? null;
  // A run the schedule (or another window) started while this session is open.
  useEffect(() => {
    if (!agentId || !activeRunId || !session?.loaded) return;
    if (session.stream?.runId === activeRunId && session.stream.state === "live") return;
    const turn = session.turns.find((entry) => entry.run.runId === activeRunId);
    if (turn && !turn.run.live) return;
    void window.desktop.cloud.watch(agentId, activeRunId, turn?.events.at(-1)?.seq ?? 0);
  }, [agentId, activeRunId, session?.loaded]);
  // A run the open chat has not shown yet (the schedule fired, or another window sent one): read the
  // history again so the turn appears with its prompt, whether it is still running or already ended.
  const lastRunAt = agent?.schedule?.lastRun?.at ?? null;
  const unseenRun = !!activeRunId && !session?.turns.some((turn) => turn.run.runId === activeRunId);
  const seen = useRef<string | null>(null);
  useEffect(() => {
    const key = `${agentId}|${lastRunAt}|${unseenRun}`;
    const changed = seen.current !== null && seen.current.startsWith(`${agentId}|`) && seen.current !== key;
    seen.current = key;
    if (agentId && changed && session?.loaded && (lastRunAt || unseenRun)) void openSession(agentId);
  }, [agentId, lastRunAt, unseenRun]);
  // While the chat is open, ask for the list again just after the next scheduled run is due, rather than at the next idle poll.
  const nextAt = agent?.schedule?.enabled ? agent.schedule.nextAt : null;
  useEffect(() => {
    if (!agentId || !nextAt) return;
    const due = Date.parse(nextAt) - Date.now();
    if (!Number.isFinite(due) || due < 0 || due > 24 * 3_600_000) return;
    const timer = setTimeout(() => void loadCloud(true), due + SCHEDULE_SETTLE_MS);
    return () => clearTimeout(timer);
  }, [agentId, nextAt]);
  return session;
}

export async function openSession(agentId: string): Promise<void> {
  wire();
  try {
    const page = await cloudCall(window.desktop.cloud.history(agentId));
    patchSession(agentId, (current) => {
      let turns = current.turns.filter((turn) => !page.turns.some((entry) => entry.run.runId === turn.run.runId));
      for (const entry of page.turns) turns = mergeEvents([...turns, { run: entry.run, events: [] }], entry.run.runId, entry.events);
      turns.sort((a, b) => a.run.startedAt.localeCompare(b.run.startedAt));
      return { ...current, turns, hasEarlier: page.hasEarlier, before: page.before, loaded: true, problem: undefined };
    });
    const live = page.turns.find((entry) => entry.run.live);
    if (live) await window.desktop.cloud.watch(agentId, live.run.runId, live.events.at(-1)?.seq ?? 0);
  } catch (error) {
    patchSession(agentId, (current) => ({ ...current, loaded: true, problem: error as CloudError }));
  }
}

export async function loadEarlier(agentId: string): Promise<void> {
  const before = snapshot.sessions[agentId]?.before;
  if (!before) return;
  const page = await cloudCall(window.desktop.cloud.history(agentId, before));
  patchSession(agentId, (current) => {
    let turns = current.turns;
    for (const entry of page.turns) turns = mergeEvents(turns, entry.run.runId, entry.events);
    turns = turns.map((turn) => page.turns.find((entry) => entry.run.runId === turn.run.runId) ? { ...turn, run: page.turns.find((entry) => entry.run.runId === turn.run.runId)!.run } : turn);
    turns.sort((a, b) => a.run.startedAt.localeCompare(b.run.startedAt));
    return { ...current, turns, hasEarlier: page.hasEarlier, before: page.before };
  });
}

/** Sends a message: the turn shows at once with the prompt; its events arrive through the stream. */
export async function sendToSession(agentId: string, prompt: string): Promise<void> {
  const run = await cloudCall(window.desktop.cloud.send(agentId, prompt));
  patchSession(agentId, (current) => current.turns.some((turn) => turn.run.runId === run.runId) ? current
    : { ...current, turns: [...current.turns, { run, events: [] }], stream: { runId: run.runId, state: "live" } });
  set({ agents: snapshot.agents.map((agent) => agent.agentId === agentId ? { ...agent, activeRunId: run.runId } : agent) });
}

/**
 * Changes an agent (Keep on, Turn off, a rename) and keeps the answer. Keep on shows at once from the
 * answer: the machine's own report of it can lag a minute.
 */
export async function changeAgent(agentId: string, patch: Parameters<typeof window.desktop.cloud.update>[1]): Promise<CloudAgent> {
  const answer = await cloudCall(window.desktop.cloud.update(agentId, patch));
  if (patch.keepOn === true && answer.keepOn) noteKeptOn(answer.agentId);
  rememberAgent(answer);
  return answer;
}

/** After a change the host answered with the agent itself. */
export function rememberAgent(agent: CloudAgent): void {
  set({ agents: [agent, ...snapshot.agents.filter((entry) => entry.agentId !== agent.agentId)] });
}
export function forgetAgent(agentId: string): void {
  const sessions = { ...snapshot.sessions };
  delete sessions[agentId];
  set({ agents: snapshot.agents.filter((entry) => entry.agentId !== agentId), sessions });
}
/** For tests of components that read the store. */
export function resetCloudStore(next: Partial<Snapshot> = {}): void {
  snapshot = { capabilities: null, agents: [], models: null, modelsFailed: false, problem: null, sessions: {}, createRequests: 0, listed: false, ...next };
  for (const listener of listeners) listener();
}

/** Opens "New cloud session" in whichever variant is showing (the start screen's "Make a cloud agent"). */
export function requestCloudCreate(): void { set({ createRequests: snapshot.createRequests + 1 }); }

/**
 * After a steer answered `run_ended`: whether the ended turn shows it delivered anyway (a steer the
 * platform queued while the machine woke). Reads the turn's whole log first, so a message is never
 * both delivered and sent again as the next turn.
 */
export async function steerLanded(agentId: string, runId: string, text: string): Promise<boolean> {
  if (steerDelivered(snapshot.sessions[agentId]?.turns ?? [], runId, text)) return true;
  try {
    const page = await cloudCall(window.desktop.cloud.history(agentId));
    const turn = page.turns.find((entry) => entry.run.runId === runId);
    if (turn) patchSession(agentId, (current) => ({ ...current, turns: mergeEvents(current.turns, runId, turn.events) }));
    return steerDelivered(page.turns, runId, text);
  } catch { return false; }
}
