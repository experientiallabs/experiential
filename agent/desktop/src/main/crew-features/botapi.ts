import { BotApiService, FENCE_INSTRUCTIONS, type BotApiMinted, type BotApiView } from "../crew/bot-api-service.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

export type { BotApiMinted, BotApiView };

/** What the bot's API tab calls (`crewFeature<BotApiApi>("botapi")`). */
export interface BotApiApi {
  view(botId: string): Promise<BotApiView>;
  /** On: a new key, returned once with its curl command. Off: the key and the "acts as you" mark are forgotten. */
  setEnabled(botId: string, enabled: boolean): Promise<BotApiView | BotApiMinted>;
  newKey(botId: string): Promise<BotApiMinted>;
  setActsAsYou(botId: string, enabled: boolean): Promise<BotApiView>;
  retry(botId: string, message: string): Promise<BotApiView>;
}

const services = new WeakMap<CrewFeatureContext, BotApiService>();
let active: BotApiService | null = null;

/** Closes the Bot API listener; the app calls it on quit. */
export async function closeBotApi(): Promise<void> {
  await active?.close();
}
const serviceFor = (ctx: CrewFeatureContext) => {
  let service = services.get(ctx);
  if (!service) services.set(ctx, service = active = new BotApiService(ctx));
  return service;
};
const id = (value: unknown, label = "bot") => {
  if (typeof value !== "string" || !/^[A-Za-z0-9-]{1,64}$/.test(value)) throw new Error(`Choose a ${label}.`);
  return value;
};
const flag = (value: unknown) => {
  if (typeof value !== "boolean") throw new Error("Say on or off.");
  return value;
};

/**
 * The Bot API: a local HTTP API on 127.0.0.1 so scripts and apps on this computer can message
 * one bot. Off by default for each bot. An API message runs fenced (no tools, marked as outside
 * input) unless the bot's key "acts as you".
 */
export const botapi = defineCrewFeature<BotApiApi>({
  id: "botapi",
  title: "Bot API",
  handlers: {
    view: (ctx, botId) => serviceFor(ctx).view(id(botId)),
    setEnabled: (ctx, botId, enabled) => serviceFor(ctx).setEnabled(id(botId), flag(enabled)),
    newKey: (ctx, botId) => serviceFor(ctx).newKey(id(botId)),
    setActsAsYou: (ctx, botId, enabled) => serviceFor(ctx).setActsAsYou(id(botId), flag(enabled)),
    retry: (ctx, botId, message) => serviceFor(ctx).retry(id(botId), id(message, "message")),
  },
  // A fenced API run gets no tools at all: not the runner's, not connectors', not other features'.
  toolPolicy: (plan, ctx) => serviceFor(ctx).apiRun(plan.conversationId) === "fenced" ? { allow: [] } : undefined,
  instructions: (plan, ctx) => serviceFor(ctx).apiRun(plan.conversationId) === "fenced" ? FENCE_INSTRUCTIONS : undefined,
  onReady: (ctx) => serviceFor(ctx).start(),
  onRemoved: async (kind, record, ctx) => { if (kind === "bot") await serviceFor(ctx).removed(record.id); },
});
