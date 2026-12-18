import { join } from "node:path";
import type { CrewChat } from "../../shared.js";
import type { CrewFeatureContext, CrewRunPlan } from "../crew-features/types.js";
import { RosterBackups } from "./backups.js";
import { CrewControlServer } from "./control.js";
import { controlApi } from "./control-api.js";
import { EventFeed } from "./control-events.js";
import { pausedChats, pauseRefusal, setPaused } from "./control-holds.js";
import type { ControlDeps } from "./control-target.js";
import { checkedName, checkedScope, ControlTokenStore, DEFAULT_TOKEN_DAYS, MAX_TOKEN_DAYS, pairingQuestion, processCommand, TOKENS_FILE, type ControlTokenView } from "./pairing.js";
import { RunWatcher } from "./runs.js";

/**
 * The control plane's life in the app: the key store, the event feed, roster backups and the
 * socket, started by the sharing feature and closed when the app quits. Also what Settings,
 * Sharing shows and changes: keys, bots allowed to drive Crew, and paused bots and channels.
 */
export const SERVE_KEY_ENV = "EXP_CODE_CREW_SERVE_KEY";

interface Running { server: CrewControlServer; tokens: ControlTokenStore; events: EventFeed; backups: RosterBackups }
let running: Running | null = null;

export type ShareDocuments = Pick<ControlDeps, "exportFile" | "applyFile" | "transcript">;

export async function startControlHost(ctx: CrewFeatureContext, documents: ShareDocuments, env: NodeJS.ProcessEnv = process.env): Promise<void> {
  await closeControlHost();
  const tokens = new ControlTokenStore({ read: () => ctx.readJson<unknown>(TOKENS_FILE, null), write: (value) => ctx.writeJson(TOKENS_FILE, value) });
  await tokens.load();
  const headless = ctx.app.headless === true;
  // A headless host trusts the one key its launcher made (exp-code crew serve); nobody can pair.
  const serveKey = env[SERVE_KEY_ENV];
  if (headless && serveKey) await tokens.registerServeKey(serveKey);
  const events = new EventFeed(ctx, ctx.app);
  events.start();
  const backups = new RosterBackups(join(ctx.dataDir, ".."), () => events.push({ kind: "roster.changed" }));
  await backups.start();
  const deps: ControlDeps = {
    ctx, runs: new RunWatcher(ctx.app), tokens, events, backups, headless, ...documents,
    askPairing: async (client, bot, signal) => {
      if (headless || !ctx.app.ask) return false;
      const question = pairingQuestion(client, await processCommand(client.parentPid), bot);
      return ctx.app.ask({ ...question, allow: "Allow" }, signal);
    },
    ...(headless ? { quit: () => process.kill(process.pid, "SIGTERM") } : {}),
  };
  const api = controlApi(deps);
  const server = new CrewControlServer(ctx.dataDir, ctx.app.version, api.auth, api.handle);
  try { await server.start(); }
  catch (error) { backups.close(); events.close(); throw error; }
  running = { server, tokens, events, backups };
}

export async function closeControlHost(): Promise<void> {
  const current = running;
  running = null;
  if (!current) return;
  current.backups.close();
  current.events.close();
  await current.server.close();
}

/** The sharing feature's instructions hook: a paused bot or channel starts no run, from anywhere. */
export function refusePaused(plan: CrewRunPlan): undefined {
  const refusal = pauseRefusal(plan);
  if (refusal) throw new Error(refusal);
  return undefined;
}

/** What Settings, Sharing lists. */
export interface ControlAccess {
  running: boolean;
  keys: ControlTokenView[];
  bots: { id: string; name: string }[];
  paused: { kind: "bot" | "channel"; id: string; name: string; at: number }[];
}

const store = () => {
  if (!running) throw new Error("Crew's control socket is not running. Restart the app.");
  return running.tokens;
};

export function controlAccess(ctx: CrewFeatureContext): ControlAccess {
  const roster = ctx.roster();
  if (!running) return { running: false, keys: [], bots: [], paused: pausedChats(roster) };
  return { running: true, keys: running.tokens.list(), paused: pausedChats(roster),
    bots: running.tokens.botControl().flatMap((id) => roster.bots.filter((bot) => bot.id === id).map((bot) => ({ id: bot.id, name: bot.name }))) };
}

/** A key made in Settings: returned once. */
export async function createControlKey(name: unknown, scope: unknown, days: unknown): Promise<{ token: string; key: ControlTokenView }> {
  const lasting = days === undefined ? DEFAULT_TOKEN_DAYS : days;
  if (typeof lasting !== "number" || lasting <= 0 || lasting > MAX_TOKEN_DAYS) throw new Error(`A key lasts 1 to ${MAX_TOKEN_DAYS} days.`);
  const minted = await store().mint({ name: checkedName(name), scope: checkedScope(scope), origin: "created", days: lasting });
  return { token: minted.token, key: minted.record };
}
export async function revokeControlKey(id: unknown): Promise<void> { await store().revoke(id); }
export async function setBotCrewControl(ctx: CrewFeatureContext, botId: unknown, allowed: unknown): Promise<void> {
  if (typeof botId !== "string" || !ctx.roster().bots.some((bot) => bot.id === botId)) throw new Error("This bot no longer exists.");
  if (typeof allowed !== "boolean") throw new Error("Say whether the bot may control Crew.");
  await store().setBotControl(botId, allowed);
}
export async function setChatPaused(ctx: CrewFeatureContext, chat: unknown, paused: unknown): Promise<void> {
  const value = chat as CrewChat;
  if ((value?.kind !== "bot" && value?.kind !== "channel") || typeof value.id !== "string") throw new Error("Choose a bot or a channel.");
  if (typeof paused !== "boolean") throw new Error("Say whether to pause.");
  await setPaused(ctx, { kind: value.kind, id: value.id }, paused);
}
