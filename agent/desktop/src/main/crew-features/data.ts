import { rm } from "node:fs/promises";
import type { CrewChat } from "../../shared.js";
import { tableName, type QueryResult } from "./data-sql.js";
import { ChatDatabase, databaseFile, type TableInfo } from "./data-store.js";
import { dataTools, viewsFile, type DataView, type ViewsFile } from "./data-tools.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

/**
 * Data: a local SQLite database per bot and per channel, the `data_*` tools on it, the Data
 * profile tab, chart and table cards, and the helper-model tools `decide` and `extract`.
 */

export interface DataApi {
  tables(chat: CrewChat): Promise<TableInfo[]>;
  preview(chat: CrewChat, table: string): Promise<QueryResult>;
  remove(chat: CrewChat, table: string): Promise<boolean>;
  view(conversationId: string, id: number): Promise<DataView | null>;
}

function chatOf(ctx: CrewFeatureContext, value: unknown): CrewChat {
  const chat = (value ?? {}) as Partial<CrewChat>;
  const roster = ctx.roster();
  const known = chat.kind === "bot" ? roster.bots.some((bot) => bot.id === chat.id) : chat.kind === "channel" ? roster.channels.some((channel) => channel.id === chat.id) : false;
  if (!known || typeof chat.id !== "string") throw new Error("That bot or channel no longer exists.");
  return { kind: chat.kind!, id: chat.id };
}

const database = (ctx: CrewFeatureContext, chat: CrewChat) => new ChatDatabase(databaseFile(ctx.dataDir, chat));

export const data = defineCrewFeature<DataApi>({
  id: "data",
  title: "Data",
  handlers: {
    tables: async (ctx, chat) => database(ctx, chatOf(ctx, chat)).tables(),
    preview: async (ctx, chat, table) => database(ctx, chatOf(ctx, chat)).preview(table),
    remove: async (ctx, chat, table) => {
      const name = tableName(table, "table");
      if (!await ctx.app.confirm(`Delete ${name}?`, "The table and its rows are removed from this database.", "Delete")) return false;
      await database(ctx, chatOf(ctx, chat)).remove(name);
      return true;
    },
    view: async (ctx, conversationId, id) => {
      const chat = typeof conversationId === "string" ? ctx.chatFor(conversationId) : null;
      if (!chat) return null;
      const stored = await ctx.readJson<ViewsFile>(viewsFile({ chat }), { views: [] });
      return stored.views.find((view) => view.id === id) ?? null;
    },
  },
  tools: (plan, ctx) => dataTools(plan, ctx),
  onRemoved: async (kind, record, ctx) => {
    const chat: CrewChat = { kind, id: record.id };
    const path = databaseFile(ctx.dataDir, chat);
    await Promise.all([path, `${path}-wal`, `${path}-shm`].map((file) => rm(file, { force: true })));
    await ctx.writeJson(viewsFile({ chat }), { views: [] } satisfies ViewsFile);
  },
});
