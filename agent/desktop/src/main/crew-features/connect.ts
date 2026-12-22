import { connectorDirectory, directoryConnector } from "../../connector-directory.js";
import type { ConnectorStatus, CrewChat } from "../../shared.js";
import { randomUUID } from "node:crypto";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

/** The first line of a request_connector result: the card the transcript draws. */
export const CONNECT_CARD_MARKER = "crew-connect-card ";
/** What the card needs: which app, why, for which bot, and where to continue. */
export interface ConnectCardData {
  connector: { id: string; name: string; description: string; category?: string };
  reason: string;
  botId: string;
  botName: string;
  chat: CrewChat;
  /** Other apps of the same kind, for "Also useful". */
  related: { id: string; name: string; description: string }[];
}

const MAX_RELATED = 3;
/** The requests still waiting in the Inbox's "Apps to connect", newest last. */
export const MAX_REQUESTS = 20;
export interface ConnectRequest { id: string; at: number; card: ConnectCardData }
/** What the window calls: the waiting requests, and one answered or put away. */
export interface ConnectApi {
  requests(): Promise<ConnectRequest[]>;
  settle(id: string): Promise<void>;
}
const REQUESTS = "requests.json";
async function readRequests(ctx: CrewFeatureContext): Promise<ConnectRequest[]> {
  const saved = await ctx.readJson<unknown>(REQUESTS, []);
  return Array.isArray(saved) ? saved.filter((entry): entry is ConnectRequest => !!entry && typeof entry.id === "string" && typeof entry.at === "number" && !!entry.card?.connector) : [];
}

/** The connector a request names: an exact id or name, else the best match in names and descriptions. */
export function findConnector(rows: readonly ConnectorStatus[], query: string): ConnectorStatus | undefined {
  const wanted = query.trim().toLowerCase();
  if (!wanted) return undefined;
  const exact = rows.find((row) => row.id === wanted || row.name.toLowerCase() === wanted);
  if (exact) return exact;
  const words = wanted.split(/\s+/).filter((word) => word.length > 2);
  const scored = rows.map((row) => {
    const name = row.name.toLowerCase();
    const text = `${name} ${row.description.toLowerCase()}`;
    const score = (name.includes(wanted) ? 10 : 0) + words.reduce((sum, word) => sum + (name.includes(word) ? 3 : text.includes(word) ? 1 : 0), 0);
    return { row, score };
  }).filter((entry) => entry.score > 0).sort((a, b) => b.score - a.score);
  return scored[0]?.row;
}

/**
 * Lets a bot ask for an app it needs: a card in the chat runs the app's usual connect flow, gives
 * the bot access, and continues the conversation. The bot never sees a sign-in or a key.
 */
export const connect = defineCrewFeature<ConnectApi>({
  id: "connect",
  title: "Connect apps",
  handlers: {
    // A request whose bot is gone, or whose app the bot already has, is not waiting on anyone.
    requests: async (ctx) => (await readRequests(ctx)).filter((entry) => ctx.roster().bots.some((bot) => bot.id === entry.card.botId)
      && !(ctx.app.conversation(ctx.roster().bots.find((bot) => bot.id === entry.card.botId)!.conversationId).connectors ?? []).some((granted) => granted.id === entry.card.connector.id)),
    settle: async (ctx, id) => {
      const before = await readRequests(ctx);
      const after = before.filter((entry) => entry.id !== id);
      if (after.length !== before.length) { await ctx.writeJson(REQUESTS, after); ctx.emit("requests"); }
    },
  },
  tools: (plan, ctx) => [{
    name: "request_connector",
    description: "Ask the user to connect an app (GitHub, Slack, Linear, Notion, a mail or calendar server, and others in the app's connector directory) "
      + "when you need its tools and do not have them. Shows the user a card that connects it and gives you access; then end your turn and wait. "
      + "Give the app's name or what you need it for, and one sentence on why.",
    parameters: { type: "object", properties: {
      app: { type: "string", description: "The app's name, or what it should do (\"issue tracker\")." },
      reason: { type: "string", description: "One sentence for the user on why you need it." },
    }, required: ["app", "reason"], additionalProperties: false },
    readOnly: true,
    approval: "never",
    run: async (args) => {
      const query = typeof args.app === "string" ? args.app.slice(0, 200) : "";
      const reason = typeof args.reason === "string" ? args.reason.trim().slice(0, 300) : "";
      if (!query.trim()) throw new Error("Name the app you need.");
      const rows = await ctx.app.connectors();
      const found = findConnector(rows, query);
      if (!found) return `No app in the connector directory matches "${query}". Tell the user what you need; they can add a custom server in Settings, Connectors.`;
      const current = ctx.app.conversation(plan.speaker.conversationId).connectors ?? [];
      if (found.connectionId && current.some((entry) => entry.id === found.id)) return `${found.name} is already connected and available to you. Use its tools.`;
      const category = directoryConnector(found.id)?.category;
      const related = category ? connectorDirectory.filter((entry) => entry.category === category && entry.id !== found.id).slice(0, MAX_RELATED)
        .map(({ id, name, description }) => ({ id, name, description })) : [];
      const card: ConnectCardData = {
        connector: { id: found.id, name: found.name, description: found.description, ...(category ? { category } : {}) },
        reason, botId: plan.speaker.id, botName: plan.speaker.name, chat: plan.chat, related,
      };
      // The Inbox's "Apps to connect" answers it too, until it is answered or put away (one per bot and app).
      const kept = (await readRequests(ctx)).filter((entry) => !(entry.card.botId === card.botId && entry.card.connector.id === card.connector.id));
      await ctx.writeJson(REQUESTS, [...kept, { id: randomUUID(), at: Date.now(), card }].slice(-MAX_REQUESTS));
      ctx.emit("requests");
      return `${CONNECT_CARD_MARKER}${JSON.stringify(card)}\nShowed the user a card to connect ${found.name}${found.connectionId ? ` (connected, but not given to ${plan.speaker.name})` : ""}. `
        + "End your turn now; the conversation continues when they have connected it.";
    },
  }],
});
