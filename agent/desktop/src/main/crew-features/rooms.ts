import { stat } from "node:fs/promises";
import { reactionsOf } from "../crew/reactions.js";
import { dirname } from "node:path";
import { readDepartmentsFile } from "./departments.js";
import { ID } from "../crew-roster.js";
import { DEFAULT_ROUTING, ROOMS_FEATURE, type RoomSettings, type RoomsApi, type RoomThread, type RoutingSettings } from "../../crew-rooms.js";
import { RoomEngine, type Availability, type RoomHost, type RoomLog } from "../crew/rooms.js";
import { PostBudget, roomTools } from "../crew/room-tools.js";
import { teamTools } from "../crew/team-tools.js";
import { appHelperModel } from "./app-models.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

const checkedId = (value: unknown, what = "a channel") => {
  if (typeof value !== "string" || !ID.test(value)) throw new Error(`Choose ${what}.`);
  return value;
};
const optionalId = (value: unknown) => value === undefined || value === null ? undefined : checkedId(value, "a thread");

/** Departments for @Department mentions, from the departments feature's file. */
async function departments(ctx: CrewFeatureContext): Promise<{ name: string; botIds: string[]; paused?: boolean }[]> {
  return readDepartmentsFile(dirname(ctx.dataDir)).catch(() => []);
}

async function routing(ctx: CrewFeatureContext): Promise<RoutingSettings> {
  const saved = await ctx.readJson<Partial<RoutingSettings>>("routing.json", {});
  // A routing model chosen for channels wins; else the app's helper model (Settings), else the built-in one.
  return { enabled: typeof saved.enabled === "boolean" ? saved.enabled : DEFAULT_ROUTING.enabled, model: typeof saved.model === "string" && saved.model ? saved.model : appHelperModel() ?? DEFAULT_ROUTING.model };
}

/**
 * Whether a member can answer. A paused department's bots cannot; "busy" is for the run scheduler
 * to report (a bot at its parallel limit), set through `setAvailability` when it is connected.
 */
let busyCheck: ((botId: string) => boolean) | null = null;
/** Lets the run scheduler say a bot is busy elsewhere, so its channel turns wait for it. */
export function setAvailability(check: ((botId: string) => boolean) | null): void { busyCheck = check; }
async function availability(ctx: CrewFeatureContext, botId: string): Promise<Availability> {
  if (!ctx.roster().bots.some((bot) => bot.id === botId)) return "unavailable";
  if ((await departments(ctx)).some((department) => department.paused && department.botIds.includes(botId))) return "paused";
  return busyCheck?.(botId) ? "busy" : "free";
}

let engine: RoomEngine | null = null;
const budget = new PostBudget();
/** One engine per app, made on first use from the feature's context. */
function roomsOf(ctx: CrewFeatureContext): RoomEngine {
  if (engine) return engine;
  const host: RoomHost = {
    roster: () => ctx.roster(),
    runTurn: (request) => ctx.runTurn(request),
    history: (id) => ctx.history(id),
    stop: (id) => ctx.stop(id),
    gateway: () => ctx.gateway(),
    routing: () => routing(ctx),
    departments: () => departments(ctx),
    availability: (botId) => availability(ctx, botId),
    turnLimit: (conversationId) => ctx.app.turnLimit?.(conversationId) ?? undefined,
    saveSettings: (channelId, settings) => ctx.setExtension({ kind: "channel", id: channelId }, settings),
    steer: (conversationId, text) => ctx.steer(conversationId, text),
    missingFolder: async (channel) => {
      if (channel.folder.kind !== "project") return null;
      const there = await stat(channel.folder.path).then((entry) => entry.isDirectory(), () => false);
      return there ? null : channel.folder.path;
    },
    load: (conversationId) => ctx.readJson<RoomLog | null>(`room-${conversationId}.json`, null),
    save: (conversationId, log) => ctx.writeJson(`room-${conversationId}.json`, log),
    changed: (channelId) => ctx.emit("changed", { channelId }),
    report: (error) => ctx.emit("error", { message: error.message }),
    threads: {
      load: (channelId) => ctx.readJson<RoomThread[] | null>(`threads-${channelId}.json`, null),
      save: (channelId, threads) => ctx.writeJson(`threads-${channelId}.json`, threads),
      newConversation: (project) => ctx.newConversation(project),
      forkConversation: (id) => ctx.forkConversation(id),
      deleteConversation: (id) => ctx.deleteConversation(id),
      history: (id) => ctx.history(id),
      changed: (channelId) => ctx.emit("changed", { channelId }),
      now: () => Date.now(),
    },
  };
  return engine = new RoomEngine(host);
}
function channelOf(ctx: CrewFeatureContext, channelId: unknown) {
  const id = checkedId(channelId);
  const channel = ctx.roster().channels.find((entry) => entry.id === id);
  if (!channel) throw new Error("This channel no longer exists.");
  return channel;
}

/**
 * Channels as group chats: who answers (the lead, everyone, only who is mentioned, or a pick by a
 * small gateway model), threads, rounds and turns per member, bot-to-bot @mention chains, the queue
 * of messages sent while a thread works, holds, "Finish together" goal runs and the channel tools.
 */
export const rooms = defineCrewFeature<RoomsApi>({
  id: ROOMS_FEATURE,
  title: "Channels",
  handlers: {
    state: (ctx, channelId, conversationId) => roomsOf(ctx).state(checkedId(channelId), optionalId(conversationId)),
    waiting: (ctx) => roomsOf(ctx).waitingConversations(),
    reactions: (ctx, conversationId) => reactionsOf(ctx, conversationId),
    threads: (ctx, channelId) => {
      const rooms = roomsOf(ctx);
      return rooms.threads.summaries(channelOf(ctx, channelId), (id) => ({ ...rooms.origins(id), ...(rooms.working(id) ? { working: rooms.working(id) } : {}) }));
    },
    newThread: async (ctx, channelId, text) => {
      const channel = channelOf(ctx, channelId);
      if (text !== undefined && (typeof text !== "string" || text.length > 100_000)) throw new Error("Invalid message.");
      const thread = await roomsOf(ctx).threads.create(channel);
      if (typeof text === "string" && text.trim()) {
        budget.human(channel.id);
        await roomsOf(ctx).post(channel, text, undefined, thread.conversationId);
      }
      return { conversationId: thread.conversationId };
    },
    updateThread: async (ctx, channelId, conversationId, change) => {
      const channel = channelOf(ctx, channelId);
      const id = checkedId(conversationId, "a thread");
      const next = (change ?? {}) as { title?: unknown; pinned?: unknown; archived?: unknown; closed?: unknown };
      if (next.title !== undefined && (typeof next.title !== "string" || next.title.length > 80)) throw new Error("A thread title has at most 80 characters.");
      const rooms = roomsOf(ctx);
      const before = (await rooms.threads.list(channel)).find((thread) => thread.conversationId === id);
      await rooms.threads.update(channel, id, (thread) => {
        if (typeof next.title === "string") { thread.title = next.title.trim(); thread.titledBy = "user"; }
        if (typeof next.pinned === "boolean") thread.pinned = next.pinned;
        if (typeof next.archived === "boolean") { if (next.archived) thread.archivedAt = Date.now(); else delete thread.archivedAt; }
        if (typeof next.closed === "boolean") {
          if (next.closed) { thread.closedAt = Date.now(); thread.closedBy = "user"; } else { delete thread.closedAt; delete thread.closedBy; }
          delete thread.closing;
        }
      });
      if (typeof next.closed === "boolean" && !!before?.closedAt !== next.closed) {
        const room = await rooms.room(channel.id, id);
        rooms.row(room, next.closed ? "closed" : "reopened", next.closed ? "You closed this thread." : "You reopened this thread.");
      }
    },
    forkThread: async (ctx, channelId, conversationId) => {
      const thread = await roomsOf(ctx).threads.fork(channelOf(ctx, channelId), checkedId(conversationId, "a thread"));
      return { conversationId: thread.conversationId };
    },
    deleteThreads: (ctx, channelId, ids) => {
      if (!Array.isArray(ids)) throw new Error("Choose threads to delete.");
      return roomsOf(ctx).threads.remove(channelOf(ctx, channelId), ids.map((id) => checkedId(id, "a thread")));
    },
    markRead: async (ctx, channelId, conversationId) => {
      const channel = channelOf(ctx, channelId);
      await roomsOf(ctx).threads.update(channel, checkedId(conversationId, "a thread"), (thread) => { thread.unread = false; });
    },
    continueFresh: async (ctx, channelId, conversationId) => ({ conversationId: await roomsOf(ctx).continueFresh(checkedId(channelId), checkedId(conversationId, "a thread")) }),
    routing: (ctx) => routing(ctx),
    setRouting: async (ctx, change) => {
      const next = { ...await routing(ctx), ...(change && typeof change === "object" ? change as Partial<RoutingSettings> : {}) };
      if (typeof next.enabled !== "boolean" || typeof next.model !== "string" || !next.model.trim() || next.model.length > 512) throw new Error("Choose a routing model.");
      await ctx.writeJson("routing.json", next);
      return next;
    },
    configure: (ctx, channelId, change) => roomsOf(ctx).configure(checkedId(channelId), (change ?? {}) as Partial<RoomSettings>),
    hold: async (ctx, channelId, botId, held) => {
      const channel = channelOf(ctx, channelId);
      if (typeof botId !== "string" || typeof held !== "boolean") throw new Error("Choose a member to hold or resume.");
      const rooms = roomsOf(ctx);
      const current = rooms.settings(channel).holds;
      const settings = await rooms.configure(channel.id, { holds: held ? [...current, botId] : current.filter((entry) => entry !== botId) });
      if (held) for (const thread of await rooms.threads.list(channel)) if (rooms.working(thread.conversationId) === botId) await ctx.stop(thread.conversationId);
      return settings;
    },
    unqueue: (ctx, channelId, queuedId, conversationId) => roomsOf(ctx).unqueue(checkedId(channelId), String(queuedId), optionalId(conversationId)),
    stop: (ctx, channelId, conversationId) => roomsOf(ctx).stop(checkedId(channelId), optionalId(conversationId)),
  },
  dispatch: ({ channel, prompt, skill, thread, mode }, ctx) => {
    budget.human(channel.id);
    return roomsOf(ctx).post(channel, prompt, skill, thread, mode === "steer");
  },
  owner: (conversationId, ctx) => {
    const channelId = roomsOf(ctx).threads.owner(conversationId);
    return channelId ? { kind: "channel", id: channelId, thread: conversationId } : null;
  },
  tools: (plan, ctx) => [...roomTools(plan, ctx, roomsOf(ctx), budget), ...teamTools(plan, ctx, roomsOf(ctx))],
  onReady: async (ctx) => {
    const ids = ctx.roster().channels.map((channel) => channel.id);
    await roomsOf(ctx).threads.preload(ids);
    await roomsOf(ctx).resume(ids);
  },
  onRunEnd: (run, ctx) => roomsOf(ctx).ended(run.runId, run.status),
  onRemoved: async (kind, record, ctx) => { if (kind === "channel") await roomsOf(ctx).threads.forget(record.id); },
});

/**
 * For the board: a new thread in a channel for one card, titled after it, or null before the
 * channels feature is ready (the card then runs in its owner's own chat).
 */
export async function startCardThread(channelId: string, title: string): Promise<string | null> {
  if (!engine) return null;
  const channel = engine.host.roster().channels.find((entry) => entry.id === channelId);
  if (!channel) return null;
  const made = await engine.threads.create(channel);
  await engine.threads.update(channel, made.conversationId, (thread) => { thread.title = title.slice(0, 80); thread.titledBy = "model"; });
  return made.conversationId;
}
/** Whether a card's thread is still there (not deleted). */
export async function cardThreadExists(channelId: string, conversationId: string): Promise<boolean> {
  if (!engine) return false;
  const channel = engine.host.roster().channels.find((entry) => entry.id === channelId);
  return !!channel && (await engine.threads.list(channel)).some((thread) => thread.conversationId === conversationId && !thread.archivedAt);
}
/** A channel thread's title, for a line that names where something happened ("in its thread #Draft"). */
export function threadTitleOf(conversationId: string): string | null {
  if (!engine) return null;
  const channelId = engine.threads.owner(conversationId);
  return channelId ? engine.threads.cachedTitle(channelId, conversationId) : null;
}

/** For tests: forgets the engine, so the next context makes a new one. */
export function resetRooms(): void { engine = null; }
