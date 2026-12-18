import { crewAgentName, type CrewBot, type CrewChannel, type CrewChat, type CrewRoster } from "../../shared.js";
import type { CrewFeatureContext } from "../crew-features/types.js";
import { ControlError, CONTROL_PROTOCOL, type ControlHandler } from "./control.js";
import type { RunWatcher, WaitOutcome } from "./runs.js";
import type { ExportTarget, ImportPlan } from "./share-build.js";
import type { InstallOutcome } from "./share-service.js";
import { summarizeTurn } from "./transcript.js";

/** What the control API needs from the sharing feature. */
export interface ControlDeps {
  ctx: CrewFeatureContext;
  runs: RunWatcher;
  exportFile(target: ExportTarget): Promise<{ markdown: string; fileName: string; removedSecrets: number }>;
  applyFile(markdown: string, options: { dryRun: boolean; enableSkills: boolean }): Promise<{ plan: ImportPlan; result?: InstallOutcome["result"] }>;
  transcript(chat: CrewChat): Promise<{ markdown: string; fileName: string }>;
}

export const MAX_CONTROL_TEXT = 100_000;
export const MAX_WAIT_MS = 60 * 60 * 1000;
export const DEFAULT_WAIT_MS = 10 * 60 * 1000;
const MAX_MESSAGES = 100;

type Record_ = { kind: "bot"; bot: CrewBot } | { kind: "channel"; channel: CrewChannel };

/**
 * A bot or channel named by id, name or agent name (`nova`), case-insensitively. `kind` narrows the
 * search; a name that matches both a bot and a channel must say which.
 */
export function resolveTarget(roster: CrewRoster, target: unknown, kind?: unknown): Record_ {
  if (typeof target !== "string" || !target.trim() || target.length > 200) throw new ControlError("invalid", "Name a bot or a channel.");
  if (kind !== undefined && kind !== "bot" && kind !== "channel") throw new ControlError("invalid", "The kind is bot or channel.");
  const wanted = target.trim();
  const lower = wanted.toLowerCase();
  const slug = crewAgentName({ name: wanted });
  const matches = <T extends { id: string; name: string }>(records: T[]) => records.filter((record) => record.id === wanted)
    .concat(records.filter((record) => record.id !== wanted && record.name.toLowerCase() === lower))
    .concat(records.filter((record) => record.id !== wanted && record.name.toLowerCase() !== lower && crewAgentName(record) === slug));
  const bots = kind === "channel" ? [] : matches(roster.bots);
  const channels = kind === "bot" ? [] : matches(roster.channels);
  if (bots.length && channels.length) throw new ControlError("invalid", `"${wanted}" names a bot and a channel. Add --bot or --channel.`);
  if (bots[0]) return { kind: "bot", bot: bots[0] };
  if (channels[0]) return { kind: "channel", channel: channels[0] };
  throw new ControlError("not_found", `No bot or channel is named "${wanted}". Run exp-code crew list to see them.`);
}

const chatOf = (record: Record_): CrewChat => record.kind === "bot" ? { kind: "bot", id: record.bot.id } : { kind: "channel", id: record.channel.id };
const conversationOf = (record: Record_) => record.kind === "bot" ? record.bot.conversationId : record.channel.conversationId;
const describe = (record: Record_) => record.kind === "bot" ? { kind: "bot", id: record.bot.id, name: record.bot.name } : { kind: "channel", id: record.channel.id, name: record.channel.name };

function number(value: unknown, fallback: number, max: number, label: string): number {
  if (value === undefined || value === null) return fallback;
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) throw new ControlError("invalid", `${label} must be a positive number.`);
  return Math.min(Math.floor(value), max);
}
function flag(value: unknown, label: string): boolean {
  if (value === undefined) return false;
  if (typeof value !== "boolean") throw new ControlError("invalid", `${label} must be true or false.`);
  return value;
}

/** The control socket's methods. Every method is bounded: text size, page size and wait time. */
export function controlApi(deps: ControlDeps): ControlHandler {
  const { ctx, runs } = deps;
  const app = ctx.app;
  const working = (conversationId: string) => app.activeRuns().some((run) => run.conversationId === conversationId);
  const nameOf = (roster: CrewRoster, id: string) => roster.bots.find((bot) => bot.id === id)?.name ?? "";
  const outcome = (record: Record_, result: WaitOutcome) => ({ target: describe(record), ...result });

  const methods: Record<string, (params: Record<string, unknown>, signal: AbortSignal) => Promise<unknown>> = {
    async health() {
      const models = await app.models().catch(() => []);
      const roster = ctx.roster();
      return { protocol: CONTROL_PROTOCOL, version: app.version, signedIn: models.length > 0, models: models.length,
        bots: roster.bots.length, channels: roster.channels.length, running: app.activeRuns().length };
    },
    async list() {
      const roster = ctx.roster();
      return {
        bots: roster.bots.map((bot) => ({ id: bot.id, name: bot.name, role: bot.role, model: bot.model, color: bot.color, working: working(bot.conversationId), unread: bot.unread, hidden: bot.hidden })),
        channels: roster.channels.map((channel) => ({ id: channel.id, name: channel.name, lead: nameOf(roster, channel.leadId), members: channel.memberIds.map((id) => nameOf(roster, id)),
          responder: channel.responder, working: working(channel.conversationId), unread: channel.unread })),
      };
    },
    async models() {
      return (await app.models()).map((model) => ({ id: model.id, ...(model.name ? { name: model.name } : {}), ...(model.resolvesTo ? { resolvesTo: model.resolvesTo.name ?? model.resolvesTo.id } : {}) }));
    },
    async messages(params) {
      const roster = ctx.roster();
      const record = resolveTarget(roster, params.target, params.kind);
      const limit = number(params.limit, 20, MAX_MESSAGES, "The limit") || 20;
      const speakers = record.kind === "channel" ? app.roster.speakers(record.channel.id) : {};
      const turns = (await app.history(conversationOf(record))).slice(-limit).map(summarizeTurn);
      return { target: describe(record), messages: turns.map((turn) => ({ ...turn, from: record.kind === "bot" ? record.bot.name : nameOf(roster, speakers[turn.runId] ?? record.channel.leadId) })) };
    },
    async send(params, signal) {
      const record = resolveTarget(ctx.roster(), params.target, params.kind);
      if (typeof params.text !== "string" || !params.text.trim()) throw new ControlError("invalid", "Write a message to send.");
      if (params.text.length > MAX_CONTROL_TEXT) throw new ControlError("invalid", `Messages are at most ${MAX_CONTROL_TEXT.toLocaleString("en-US")} characters.`);
      const wait = flag(params.wait, "wait");
      const timeoutMs = number(params.timeoutMs, DEFAULT_WAIT_MS, MAX_WAIT_MS, "The timeout");
      const stopOnInput = params.onInput !== "wait";
      const conversationId = conversationOf(record);
      if (working(conversationId)) throw new ControlError("busy", `${describe(record).name} is already working. Wait for it or stop it first.`);
      let conversation;
      try { conversation = await ctx.send(chatOf(record), params.text); }
      catch (error) {
        const message = (error as Error).message;
        throw new ControlError(/already working/i.test(message) ? "busy" : /sign in|signing in/i.test(message) ? "unavailable" : "failed", message);
      }
      const runId = conversation.runs.at(-1)!;
      if (!wait) return { target: describe(record), runId, status: "started" };
      return outcome(record, await runs.wait(conversationId, runId, { timeoutMs, stopOnInput, signal }));
    },
    async wait(params, signal) {
      const record = resolveTarget(ctx.roster(), params.target, params.kind);
      const conversationId = conversationOf(record);
      const all = app.conversation(conversationId).runs;
      const runId = params.runId === undefined ? all.at(-1) : typeof params.runId === "string" && all.includes(params.runId) ? params.runId : undefined;
      if (!runId) throw new ControlError("not_found", params.runId === undefined ? `${describe(record).name} has no messages yet.` : "This conversation has no such run.");
      const timeoutMs = number(params.timeoutMs, DEFAULT_WAIT_MS, MAX_WAIT_MS, "The timeout");
      return outcome(record, await runs.wait(conversationId, runId, { timeoutMs, stopOnInput: params.onInput !== "wait", signal }));
    },
    async stop(params) {
      const record = resolveTarget(ctx.roster(), params.target, params.kind);
      const conversationId = conversationOf(record);
      const was = working(conversationId);
      if (was) await app.stop(conversationId);
      return { target: describe(record), stopped: was };
    },
    async export(params) {
      const kind = params.kind ?? (params.target === undefined ? "team" : undefined);
      if (kind === "team") {
        if (params.name !== undefined && typeof params.name !== "string") throw new ControlError("invalid", "The team name must be text.");
        return deps.exportFile({ kind: "team", ...(params.name ? { name: params.name } : {}) });
      }
      const record = resolveTarget(ctx.roster(), params.target, kind);
      return deps.exportFile(record.kind === "bot" ? { kind: "bot", id: record.bot.id } : { kind: "channel", id: record.channel.id });
    },
    async apply(params) {
      if (typeof params.markdown !== "string" || !params.markdown.trim()) throw new ControlError("invalid", "Send the Crew file's text.");
      return deps.applyFile(params.markdown, { dryRun: flag(params.dryRun, "dryRun"), enableSkills: flag(params.enableSkills, "enableSkills") });
    },
    async transcript(params) {
      return deps.transcript(chatOf(resolveTarget(ctx.roster(), params.target, params.kind)));
    },
  };

  return async (method, params, signal) => {
    const action = Object.hasOwn(methods, method) ? methods[method] : undefined;
    if (!action) throw new ControlError("invalid", `Unknown method "${method}".`);
    try { return await action(params, signal); }
    catch (error) {
      if (error instanceof ControlError) throw error;
      throw new ControlError("failed", (error as Error).message);
    }
  };
}
