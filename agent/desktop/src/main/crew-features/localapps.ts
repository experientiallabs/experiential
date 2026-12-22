import { app as electronApp, shell } from "electron";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import type { CrewChat } from "../../shared.js";
import { workspaceFile } from "../storage.js";
import { collectAppFiles, hashFiles, LocalAppStore, writeFiles, type LocalApp } from "../crew/local-apps.js";
import { clearLocalAppStorage, openLocalAppWindow, reloadLocalAppWindow } from "../crew/local-apps-electron.js";
import { ChatApps, type ChatApp } from "../crew/local-apps-mcp.js";
import { localAppServer } from "../crew/local-apps-serve.js";
import { addLauncher, rememberSize, removeLauncher, savedSize, type WindowSize } from "../crew/local-app-launchers.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

export type { ChatApp, LocalApp };

/** A saved app as the window shows it: the chat it came from as it is now. */
export interface LocalAppCard extends LocalApp {
  /** The version the app shows. */
  shown: number;
  /** False once the bot or channel was removed. */
  chatExists: boolean;
  /** A launcher for it is on the desktop. */
  onDesktop: boolean;
}

/** What the renderer calls (`crewFeature<LocalAppsApi>("localapps")`). */
export interface LocalAppsApi {
  list(): Promise<LocalAppCard[]>;
  /** Saves a page of a chat's folder as an app (or adds a version to the app it already is). */
  save(chat: CrewChat, path: string): Promise<LocalAppCard>;
  rename(id: string, name: string): Promise<LocalAppCard>;
  /** Keeps showing version `n`; `null` follows the newest. */
  keep(id: string, n: number | null): Promise<LocalAppCard>;
  remove(id: string): Promise<void>;
  /** Opens the app in its own window, at the size it was last left at. */
  open(id: string): Promise<void>;
  /** Puts a launcher on the desktop that opens the app; Remove takes it off again. */
  addToDesktop(id: string): Promise<LocalAppCard>;
  removeFromDesktop(id: string): Promise<LocalAppCard>;
  /** A live preview address for a page in a chat's folder. */
  preview(chat: CrewChat, path: string): Promise<{ url: string }>;
  openInBrowser(chat: CrewChat, path: string): Promise<void>;
  /** The app a connector tool names, when that connector may show apps in chat. */
  chatApp(conversationId: string, tool: string): Promise<ChatApp | null>;
  /** A read-only tool call from a connector app to its own server. */
  chatAppCall(host: string, name: string, args: unknown): Promise<string>;
  /** Opens an https link a page asked for in the user's browser. */
  openLink(url: string): Promise<void>;
}

interface Parts { store: LocalAppStore; chatApps: ChatApps; pagesRoot: string }
const parts = new WeakMap<CrewFeatureContext, Parts>();
function partsOf(ctx: CrewFeatureContext): Parts {
  let found = parts.get(ctx);
  if (!found) {
    const store = new LocalAppStore({ root: ctx.dataDir, workspace: (id) => ctx.app.conversation(id).workspace });
    const pagesRoot = join(ctx.dataDir, "pages");
    localAppServer.attach(store, pagesRoot);
    parts.set(ctx, found = { store, pagesRoot, chatApps: new ChatApps(localAppServer, (id) => ctx.app.conversation(id).connectors ?? []) });
  }
  return found;
}

/** Apps with a desktop launcher, by id (the launcher's path); `launchers.json`. */
const launchers = new Map<string, string>();
const SIZES = "window-sizes.json", LAUNCHERS = "launchers.json";
let sizes: Record<string, WindowSize> = {};
const urlOf = (app: LocalApp, n = LocalAppStore.shown(app).n) => `crew-app://app-${app.id}-v${n}/${app.source.split("/").map(encodeURIComponent).join("/")}`;
function cardOf(ctx: CrewFeatureContext, app: LocalApp): LocalAppCard {
  const live = ctx.chatFor(app.conversationId);
  const roster = ctx.roster();
  const bot = live?.kind === "bot" ? roster.bots.find((entry) => entry.id === live.id) : undefined;
  const channel = live?.kind === "channel" ? roster.channels.find((entry) => entry.id === live.id) : undefined;
  return { ...app, chatName: bot?.name ?? channel?.name ?? app.chatName, ...(bot ? { chatColor: bot.color } : {}),
    shown: LocalAppStore.shown(app).n, chatExists: Boolean(live), onDesktop: launchers.has(app.id) };
}

function chatOf(ctx: CrewFeatureContext, value: unknown): { chat: CrewChat; conversationId: string; name: string; color?: string } {
  const chat = value as CrewChat;
  if ((chat?.kind !== "bot" && chat?.kind !== "channel") || typeof chat.id !== "string") throw new Error("Choose the bot or channel whose page this is.");
  const roster = ctx.roster();
  const record = chat.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : roster.channels.find((channel) => channel.id === chat.id);
  if (!record) throw new Error("This bot or channel was removed.");
  return { chat: { kind: chat.kind, id: chat.id }, conversationId: record.conversationId, name: record.name, ...("color" in record ? { color: record.color } : {}) };
}
const pathOf = (value: unknown) => {
  if (typeof value !== "string" || !value.trim() || value.length > 4096) throw new Error("Choose a file of this chat's folder.");
  return value.trim().replace(/^\.\//, "");
};

/** Copies a page and its files so the transcript keeps showing it as it was. */
async function showPage(ctx: CrewFeatureContext, conversationId: string, path: string): Promise<string> {
  const files = await collectAppFiles(ctx.app.conversation(conversationId).workspace, path);
  const hash = hashFiles(files).slice(0, 32);
  await writeFiles(join(partsOf(ctx).pagesRoot, hash), files);
  return hash;
}

/**
 * Local apps: pages the bots build become apps the user keeps, with a version for each change the
 * bot makes, a live preview of any page in a chat's folder, pages a bot shows in the chat, and the
 * apps connectors offer beside their tools' results.
 */
export const localapps = defineCrewFeature<LocalAppsApi>({
  id: "localapps",
  title: "Apps",
  async onReady(ctx) {
    partsOf(ctx);
    sizes = await ctx.readJson<Record<string, WindowSize>>(SIZES, {});
    const saved = await ctx.readJson<Record<string, unknown>>(LAUNCHERS, {});
    for (const [id, path] of Object.entries(saved ?? {})) if (typeof path === "string") launchers.set(id, path);
  },
  handlers: {
    list: async (ctx) => (await partsOf(ctx).store.list()).map((app) => cardOf(ctx, app)),
    save: async (ctx, chat, path) => {
      const owner = chatOf(ctx, chat);
      const app = await partsOf(ctx).store.save({ chat: owner.chat, conversationId: owner.conversationId, chatName: owner.name, ...(owner.color ? { chatColor: owner.color } : {}), source: pathOf(path) });
      ctx.emit("changed", { id: app.id });
      return cardOf(ctx, app);
    },
    rename: async (ctx, id, name) => { const app = await partsOf(ctx).store.rename(id, name); ctx.emit("changed", { id: app.id }); return cardOf(ctx, app); },
    keep: async (ctx, id, n) => {
      const app = await partsOf(ctx).store.keep(id, n);
      reloadLocalAppWindow(app.id, urlOf(app));
      ctx.emit("changed", { id: app.id });
      return cardOf(ctx, app);
    },
    remove: async (ctx, id) => {
      await partsOf(ctx).store.remove(id);
      // A removed app's launcher would open nothing: it goes too.
      const launcher = launchers.get(id as string);
      if (launcher) { await removeLauncher(launcher).catch(() => {}); launchers.delete(id as string); await ctx.writeJson(LAUNCHERS, Object.fromEntries(launchers)); }
      await clearLocalAppStorage(id as string).catch(() => {});
      ctx.emit("changed", { id });
    },
    open: async (ctx, id) => {
      const app = await partsOf(ctx).store.get(id);
      await openLocalAppWindow(app.id, app.name, urlOf(app), savedSize(sizes, app.id), (size) => {
        sizes = rememberSize(sizes, app.id, size);
        void ctx.writeJson(SIZES, sizes).catch(() => {});
      });
    },
    addToDesktop: async (ctx, id) => {
      const app = await partsOf(ctx).store.get(id);
      const old = launchers.get(app.id);
      if (old) await removeLauncher(old);
      launchers.set(app.id, await addLauncher(electronApp.getPath("desktop"), process.platform, app));
      await ctx.writeJson(LAUNCHERS, Object.fromEntries(launchers));
      ctx.emit("changed", { id: app.id });
      return cardOf(ctx, app);
    },
    removeFromDesktop: async (ctx, id) => {
      const app = await partsOf(ctx).store.get(id);
      const path = launchers.get(app.id);
      if (path) await removeLauncher(path);
      launchers.delete(app.id);
      await ctx.writeJson(LAUNCHERS, Object.fromEntries(launchers));
      ctx.emit("changed", { id: app.id });
      return cardOf(ctx, app);
    },
    preview: async (ctx, chat, path) => {
      const owner = chatOf(ctx, chat);
      const file = pathOf(path);
      const workspace = ctx.app.conversation(owner.conversationId).workspace;
      await workspaceFile(workspace, file);
      if (!/\.html?$/i.test(file)) throw new Error("Only .html files can be previewed as a page.");
      return { url: `crew-app://${localAppServer.previewHost(workspace)}/${file.split("/").map(encodeURIComponent).join("/")}` };
    },
    openInBrowser: async (ctx, chat, path) => {
      const owner = chatOf(ctx, chat);
      await shell.openExternal(pathToFileURL(await workspaceFile(ctx.app.conversation(owner.conversationId).workspace, pathOf(path))).href);
    },
    chatApp: (ctx, conversationId, tool) => {
      if (typeof conversationId !== "string" || typeof tool !== "string") throw new Error("Choose the tool whose app to show.");
      return partsOf(ctx).chatApps.find(conversationId, tool);
    },
    chatAppCall: (ctx, host, name, args) => {
      if (typeof host !== "string") throw new Error("This app is no longer connected.");
      return partsOf(ctx).chatApps.call(host, name, args);
    },
    openLink: async (ctx, url) => {
      if (typeof url !== "string" || !/^https:\/\/[^\s]+$/.test(url) || url.length > 2048) throw new Error("Only https links open from an app.");
      // A page (a bot's or an MCP server's) asks; the person decides. A page can never open a link on its own.
      if (!await ctx.app.confirm("Open this link in your browser?", `A page in the chat wants to open ${url}`, "Open link")) throw new Error("The link was not opened.");
      await shell.openExternal(url);
    },
  },
  tools: (plan, ctx) => [{
    name: "crew_show_page",
    description: "Show an HTML page from this chat's folder to the user as a live card in the chat. path is an .html file you wrote, relative to the folder; "
      + "the files it links to (styles, scripts, images) come along. The card runs the page in a sandbox with no network access, so inline or link everything it needs. "
      + "The user can save it as an app. A page can send the user's chat a message with window.parent.postMessage({ jsonrpc: \"2.0\", method: \"ui/message\", params: { content: [{ type: \"text\", text }] } }, \"*\").",
    parameters: { type: "object", properties: { path: { type: "string", description: "The .html file, relative to this chat's folder." } }, required: ["path"], additionalProperties: false },
    readOnly: true,
    approval: "never",
    run: async (args) => {
      const path = pathOf(args.path);
      const hash = await showPage(ctx, plan.conversationId, path);
      return `Showing ${path} in the chat. [page:${hash}:${path}]`;
    },
  }],
  async onRunEnd(run, ctx) {
    const { store } = partsOf(ctx);
    for (const id of await store.refreshConversation(run.conversationId)) {
      const app = await store.get(id);
      reloadLocalAppWindow(app.id, urlOf(app));
      ctx.emit("changed", { id });
    }
  },
});
