import { dirname } from "node:path";
import { readDepartmentsFile } from "./departments.js";
import { ID } from "../crew-roster.js";
import { DEFAULT_ROUTING, ROOMS_FEATURE, type RoomSettings, type RoomsApi, type RoutingSettings } from "../../crew-rooms.js";
import { RoomEngine, type RoomHost, type RoomLog } from "../crew/rooms.js";
import { PostBudget, roomTools } from "../crew/room-tools.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

const checkedChannel = (value: unknown) => {
  if (typeof value !== "string" || !ID.test(value)) throw new Error("Choose a channel.");
  return value;
};

/** Departments for @Department mentions, from the departments feature's file. */
async function departments(ctx: CrewFeatureContext): Promise<{ name: string; botIds: string[] }[]> {
  return readDepartmentsFile(dirname(ctx.dataDir)).catch(() => []);
}

async function routing(ctx: CrewFeatureContext): Promise<RoutingSettings> {
  const saved = await ctx.readJson<Partial<RoutingSettings>>("routing.json", {});
  return { enabled: typeof saved.enabled === "boolean" ? saved.enabled : DEFAULT_ROUTING.enabled, model: typeof saved.model === "string" && saved.model ? saved.model : DEFAULT_ROUTING.model };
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
    saveSettings: (channelId, settings) => ctx.setExtension({ kind: "channel", id: channelId }, settings),
    load: (channelId) => ctx.readJson<RoomLog | null>(`room-${channelId}.json`, null),
    save: (channelId, log) => ctx.writeJson(`room-${channelId}.json`, log),
    changed: (channelId) => ctx.emit("changed", { channelId }),
    report: (error) => ctx.emit("error", { message: error.message }),
  };
  return engine = new RoomEngine(host);
}

/**
 * Channels as group chats: who answers (the lead, everyone, only who is mentioned, or a pick by a
 * small gateway model), rounds and turns per member, bot-to-bot @mention chains, the queue of
 * messages sent while a channel works, holds, "Finish together" goal runs and the channel tools.
 */
export const rooms = defineCrewFeature<RoomsApi>({
  id: ROOMS_FEATURE,
  title: "Channels",
  handlers: {
    state: (ctx, channelId) => roomsOf(ctx).state(checkedChannel(channelId)),
    routing: (ctx) => routing(ctx),
    setRouting: async (ctx, change) => {
      const next = { ...await routing(ctx), ...(change && typeof change === "object" ? change as Partial<RoutingSettings> : {}) };
      if (typeof next.enabled !== "boolean" || typeof next.model !== "string" || !next.model.trim() || next.model.length > 512) throw new Error("Choose a routing model.");
      await ctx.writeJson("routing.json", next);
      return next;
    },
    configure: (ctx, channelId, change) => roomsOf(ctx).configure(checkedChannel(channelId), (change ?? {}) as Partial<RoomSettings>),
    hold: async (ctx, channelId, botId, held) => {
      const id = checkedChannel(channelId);
      const channel = ctx.roster().channels.find((entry) => entry.id === id);
      if (!channel || typeof botId !== "string" || typeof held !== "boolean") throw new Error("Choose a member to hold or resume.");
      const current = roomsOf(ctx).settings(channel).holds;
      const settings = await roomsOf(ctx).configure(id, { holds: held ? [...current, botId] : current.filter((entry) => entry !== botId) });
      const state = await roomsOf(ctx).state(id);
      if (held && state.current === botId) await ctx.stop(channel.conversationId);
      return settings;
    },
    unqueue: (ctx, channelId, queuedId) => roomsOf(ctx).unqueue(checkedChannel(channelId), String(queuedId)),
    stop: (ctx, channelId) => roomsOf(ctx).stop(checkedChannel(channelId)),
  },
  dispatch: ({ channel, prompt, skill }, ctx) => {
    budget.human(channel.id);
    return roomsOf(ctx).post(channel, prompt, skill);
  },
  tools: (plan, ctx) => roomTools(plan, ctx, roomsOf(ctx), budget),
  onReady: (ctx) => roomsOf(ctx).resume(ctx.roster().channels.map((channel) => channel.id)),
  onRunEnd: (run, ctx) => roomsOf(ctx).ended(run.runId, run.status),
});

/** For tests: forgets the engine, so the next context makes a new one. */
export function resetRooms(): void { engine = null; }
