import type { RunEvent } from "../../../../src/runner/protocol.js";
import type { CrewRoster } from "../../shared.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

/**
 * Progressive exposure: which of Crew's surfaces a person has reached. A new profile starts with the
 * basics (talk to a bot, approve, see what changed); each surface appears the first time it can mean
 * something, from facts in the person's own data (a second bot, a first file, a first card), and never
 * on a timer. Show all features (Settings > General) shows everything at once, and opening a hidden
 * page through Cmd+K or search unlocks it for good. Local only: one file per profile, never synced.
 */
export const FEATURE_IDS = ["files", "board", "problems", "automations", "workflows", "meetings", "skills", "apps", "plugins",
  "channels", "departments", "first-reply", "goals", "memory", "connectors"] as const;
export type FeatureId = typeof FEATURE_IDS[number];

/** One-time hints, each shown once at its moment (memory and connect are lines under a reply, kept until acted on or closed). */
export const NUDGE_IDS = ["call", "queue", "memory", "connect"] as const;
export type NudgeId = typeof NUDGE_IDS[number];

/** Home's Next suggestions, in the order they are offered. */
export const NEXT_IDS = ["second-bot", "channel", "automation", "connector"] as const;
export type NextId = typeof NEXT_IDS[number];

export interface NudgeMark { shown: string; closed?: string; acted?: string }

export interface DiscoveryState {
  version: 1;
  /** Every surface shows, whatever was reached. */
  showAll: boolean;
  /** When each surface was first reached. */
  unlocked: Partial<Record<FeatureId, string>>;
  nudges: Partial<Record<NudgeId, NudgeMark>>;
  dismissedNext: NextId[];
}

/** What the window reads: the saved state, and whether this install shows everything regardless (tests, managed installs). */
export interface DiscoveryView extends DiscoveryState {
  /** Hints never show (onboarding off for tests and managed installs, unless discovery is asked for). */
  hintsOff: boolean;
}

const FILE = "discovery.json";
const isFeature = (value: unknown): value is FeatureId => typeof value === "string" && (FEATURE_IDS as readonly string[]).includes(value);
const isNudge = (value: unknown): value is NudgeId => typeof value === "string" && (NUDGE_IDS as readonly string[]).includes(value);
const isNext = (value: unknown): value is NextId => typeof value === "string" && (NEXT_IDS as readonly string[]).includes(value);
const isTime = (value: unknown): value is string => typeof value === "string" && value.length <= 40 && !Number.isNaN(Date.parse(value));

export function emptyDiscovery(showAll: boolean): DiscoveryState {
  return { version: 1, showAll, unlocked: {}, nudges: {}, dismissedNext: [] };
}

/** The saved file, checked field by field; null when there is none (or it is not ours). */
export function discoveryOf(saved: unknown): DiscoveryState | null {
  if (!saved || typeof saved !== "object" || (saved as { version?: unknown }).version !== 1) return null;
  const value = saved as Record<string, unknown>;
  const state = emptyDiscovery(value.showAll === true);
  if (value.unlocked && typeof value.unlocked === "object") {
    for (const [id, at] of Object.entries(value.unlocked as Record<string, unknown>)) if (isFeature(id) && isTime(at)) state.unlocked[id] = at;
  }
  if (value.nudges && typeof value.nudges === "object") {
    for (const [id, mark] of Object.entries(value.nudges as Record<string, unknown>)) {
      if (!isNudge(id) || !mark || typeof mark !== "object") continue;
      const { shown, closed, acted } = mark as Record<string, unknown>;
      if (!isTime(shown)) continue;
      state.nudges[id] = { shown, ...(isTime(closed) ? { closed } : {}), ...(isTime(acted) ? { acted } : {}) };
    }
  }
  if (Array.isArray(value.dismissedNext)) state.dismissedNext = [...new Set(value.dismissedNext.filter(isNext))];
  return state;
}

/** How this install treats discovery: `staged` (the default), or everything shown (onboarding off, or `EXP_CODE_DESKTOP_DISCOVERY=all`). */
export function discoveryMode(env: Record<string, string | undefined>): "staged" | "all" {
  if (env.EXP_CODE_DESKTOP_DISCOVERY === "on") return "staged";
  if (env.EXP_CODE_DESKTOP_DISCOVERY === "all") return "all";
  return env.EXP_CODE_DESKTOP_ONBOARDING === "off" ? "all" : "staged";
}

/** Tools whose first use means a surface now has something in it. */
const TOOL_UNLOCKS: Record<string, FeatureId> = {
  write: "files", edit: "files", multi_edit: "files",
  board_add_card: "board", board_move_card: "board",
  trigger: "automations", check_back: "automations",
  goal_progress: "goals", goal_done: "goals",
  skill_propose: "skills",
  post_meeting_notes: "meetings",
  memory_update: "memory",
  request_connector: "connectors",
};

/** Surfaces a run's events reach: a written file, a card, an automation, a failed run. */
export function unlocksFromEvents(events: readonly RunEvent[]): FeatureId[] {
  const found = new Set<FeatureId>();
  for (const event of events) {
    switch (event.type) {
      case "tool_end": {
        const id = TOOL_UNLOCKS[event.name];
        if (id && !event.isError) found.add(id);
        break;
      }
      case "files": if (event.files.length > 0) found.add("files"); break;
      case "run_end": if (event.status === "error") found.add("problems"); break;
      default: break;
    }
  }
  return [...found];
}

/** Whether these events carry words of a reply (a first real reply opens the call button and New automation once its run completes). */
export function hasReplyText(events: readonly RunEvent[]): boolean {
  return events.some((event) => event.type === "text" && event.delta.trim() !== "");
}

/** Surfaces the roster alone opens: a channel once two bots can share one, departments once there are five. */
export function unlocksFromRoster(roster: Pick<CrewRoster, "bots" | "channels">): FeatureId[] {
  const bots = roster.bots.filter((bot) => !bot.archivedAt).length;
  const found: FeatureId[] = [];
  if (bots >= 2 || roster.channels.length > 0) found.push("channels");
  if (bots >= 5) found.push("departments");
  return found;
}

/** Adds what is newly reached; returns the state and whether it changed. */
export function withUnlocked(state: DiscoveryState, ids: readonly FeatureId[], at: string): { state: DiscoveryState; changed: boolean } {
  const fresh = ids.filter((id) => !state.unlocked[id]);
  if (!fresh.length) return { state, changed: false };
  return { state: { ...state, unlocked: { ...state.unlocked, ...Object.fromEntries(fresh.map((id) => [id, at])) } }, changed: true };
}

/** What setup and import may name: a surface, or "bots" (always shown). */
export type UnlockKind = FeatureId | "bots";

/** The surfaces named kinds open; throws on a kind that is neither a surface nor "bots". */
export function unlockKinds(ids: unknown): FeatureId[] {
  const list = Array.isArray(ids) ? ids : [ids];
  if (!list.length || list.length > FEATURE_IDS.length + 1) throw new Error("Unknown feature.");
  for (const id of list) if (id !== "bots" && !isFeature(id)) throw new Error("Unknown feature.");
  return list.filter(isFeature);
}

export interface DiscoveryApi {
  state(): Promise<DiscoveryView>;
  /**
   * The person reached these surfaces another way: Cmd+K, a link, or setup and import (which pass what
   * they created: `["bots"]` after one bot, `["bots", "channels"]` after the starter crew, an import's
   * kinds). Bots always show, so "bots" unlocks nothing; anything unknown is refused.
   */
  unlock(ids: FeatureId | readonly UnlockKind[]): Promise<DiscoveryView>;
  setShowAll(on: boolean): Promise<DiscoveryView>;
  nudge(id: NudgeId, mark: "shown" | "closed" | "acted"): Promise<DiscoveryView>;
  dismissNext(id: NextId): Promise<DiscoveryView>;
  /** Settings > Help > Show tips again: hints show once more; what is unlocked stays. */
  resetTips(): Promise<DiscoveryView>;
}

let current: Promise<DiscoveryState> | null = null;
/** Runs that have said something so far; a run's events arrive in batches, its end separately. */
const replied = new Set<string>();
let writing: Promise<void> = Promise.resolve();

function load(ctx: CrewFeatureContext): Promise<DiscoveryState> {
  // A profile that already has bots when discovery first runs is an existing one: it keeps every surface.
  return current ??= ctx.readJson<unknown>(FILE, null).then((saved) => discoveryOf(saved) ?? emptyDiscovery(ctx.roster().bots.length > 0), () => emptyDiscovery(true));
}
function viewOf(state: DiscoveryState): DiscoveryView {
  const all = discoveryMode(process.env) === "all";
  return { ...state, showAll: state.showAll || all, hintsOff: all };
}
async function commit(ctx: CrewFeatureContext, change: (state: DiscoveryState) => DiscoveryState | null): Promise<DiscoveryView> {
  const before = await load(ctx);
  const after = change(before);
  if (!after || after === before) return viewOf(before);
  current = Promise.resolve(after);
  writing = writing.then(() => ctx.writeJson(FILE, after)).catch(() => {});
  await writing;
  const view = viewOf(after);
  ctx.emit("changed", view);
  return view;
}
const unlockAll = (ctx: CrewFeatureContext, ids: readonly FeatureId[]) =>
  commit(ctx, (state) => { const next = withUnlocked(state, ids, new Date().toISOString()); return next.changed ? next.state : null; });

export const discovery = defineCrewFeature<DiscoveryApi>({
  id: "discovery",
  title: "Crew",
  handlers: {
    state: async (ctx) => {
      await unlockAll(ctx, unlocksFromRoster(ctx.roster()));
      return viewOf(await load(ctx));
    },
    unlock: async (ctx, ids) => unlockAll(ctx, unlockKinds(ids)),
    setShowAll: async (ctx, on) => {
      if (typeof on !== "boolean") throw new Error("Choose on or off.");
      return commit(ctx, (state) => state.showAll === on ? null : { ...state, showAll: on });
    },
    nudge: async (ctx, id, mark) => {
      if (!isNudge(id) || (mark !== "shown" && mark !== "closed" && mark !== "acted")) throw new Error("Unknown hint.");
      return commit(ctx, (state) => {
        const now = new Date().toISOString();
        const before = state.nudges[id];
        if (mark === "shown" && before) return null;
        if (mark !== "shown" && before?.[mark]) return null;
        return { ...state, nudges: { ...state.nudges, [id]: { shown: before?.shown ?? now, ...before, [mark]: now } } };
      });
    },
    dismissNext: async (ctx, id) => {
      if (!isNext(id)) throw new Error("Unknown suggestion.");
      return commit(ctx, (state) => state.dismissedNext.includes(id) ? null : { ...state, dismissedNext: [...state.dismissedNext, id] });
    },
    resetTips: (ctx) => commit(ctx, (state) => ({ ...state, nudges: {}, dismissedNext: [] })),
  },
  // Writes the file on the first start, while the roster still says whether this profile is new.
  onReady: async (ctx) => { await commit(ctx, (state) => ({ ...state })); },
  onRunEvents: async (run, events, ctx) => {
    if (hasReplyText(events)) replied.add(run.runId);
    const ids = unlocksFromEvents(events);
    if (ids.length) await unlockAll(ctx, ids);
  },
  onRunEnd: async (run, ctx) => {
    const said = replied.delete(run.runId);
    if (said && run.status === "complete") await unlockAll(ctx, ["first-reply"]);
  },
});

/** For tests: forgets the loaded state. */
export function resetDiscoveryForTests(): void {
  current = null;
  replied.clear();
  writing = Promise.resolve();
}
