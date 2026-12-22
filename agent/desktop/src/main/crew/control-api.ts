import type { CrewRoster } from "../../shared.js";
import { ControlError, CONTROL_PROTOCOL, type ControlAuth, type ControlHandler } from "./control.js";
import { adminMethods } from "./control-admin.js";
import { fleetMethods } from "./control-fleet.js";
import { resultsMethods } from "./control-results.js";
import { jobMethods } from "./control-jobs.js";
import { isPaused } from "./control-holds.js";
import { SendLedger } from "./control-send-ids.js";
import {
  asControlError, chatOf, conversationOf, DEFAULT_WAIT_MS, describe, flag, MAX_CONTROL_TEXT, MAX_WAIT_MS, number, resolveTarget,
  type ControlDeps, type ControlMethods, type Record_,
} from "./control-target.js";
import type { WaitOutcome } from "./runs.js";
import { summarizeTurn } from "./transcript.js";

export { MAX_CONTROL_TEXT, MAX_WAIT_MS, resolveTarget, type ControlDeps };
const MAX_MESSAGES = 200;
/** A conversation's title from --title: one line of up to 80 characters, or undefined when absent. */
function optionalTitle(value: unknown): string | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== "string" || !value.trim() || value.length > 80 || /[\r\n]/.test(value)) throw new ControlError("invalid", "The title is one line of up to 80 characters.");
  return value.trim();
}

/** The methods that read and talk: health, list, models, messages, send, wait, stop, export, apply, transcript. */
function coreMethods(deps: ControlDeps, sends: SendLedger): ControlMethods {
  const { ctx, runs } = deps;
  const app = ctx.app;
  const working = (conversationId: string) => app.activeRuns().some((run) => run.conversationId === conversationId);
  const nameOf = (roster: CrewRoster, id: string) => roster.bots.find((bot) => bot.id === id)?.name ?? "";
  const outcome = (record: Record_, result: WaitOutcome) => ({ target: describe(record), ...result });
  const waitOptions = (params: Record<string, unknown>, signal: AbortSignal) => ({ timeoutMs: number(params.timeoutMs, DEFAULT_WAIT_MS, MAX_WAIT_MS, "The timeout"), stopOnInput: params.onInput !== "wait", signal });

  return {
    health: { access: "read", async run() {
      const models = await app.models().catch(() => []);
      const roster = ctx.roster();
      return { protocol: CONTROL_PROTOCOL, version: app.version, signedIn: models.length > 0, models: models.length, headless: deps.headless,
        bots: roster.bots.length, channels: roster.channels.length, running: app.activeRuns().length };
    } },
    list: { access: "read", async run() {
      const roster = ctx.roster();
      return {
        bots: roster.bots.map((bot) => ({ id: bot.id, name: bot.name, role: bot.role, model: bot.model, color: bot.color, working: working(bot.conversationId), unread: bot.unread, hidden: bot.hidden, paused: isPaused(bot) })),
        channels: roster.channels.map((channel) => ({ id: channel.id, name: channel.name, lead: nameOf(roster, channel.leadId), members: channel.memberIds.map((id) => nameOf(roster, id)),
          responder: channel.responder, working: working(channel.conversationId), unread: channel.unread, paused: isPaused(channel) })),
      };
    } },
    models: { access: "read", async run() {
      return (await app.models()).map((model) => ({ id: model.id, ...(model.name ? { name: model.name } : {}), ...(model.resolvesTo ? { resolvesTo: model.resolvesTo.name ?? model.resolvesTo.id } : {}),
        ...(model.contextWindow ? { contextWindow: model.contextWindow } : {}) }));
    } },
    messages: { access: "read", async run(params) {
      const roster = ctx.roster();
      const record = resolveTarget(roster, params.target, params.kind);
      const limit = number(params.limit, 30, MAX_MESSAGES, "The limit") || 30;
      const speakers = record.kind === "channel" ? app.roster.speakers(record.channel.id) : {};
      const turns = (await app.history(conversationOf(record))).slice(-limit).map(summarizeTurn);
      return { target: describe(record), messages: turns.map((turn) => ({ ...turn, from: record.kind === "bot" ? record.bot.name : nameOf(roster, speakers[turn.runId] ?? record.channel.leadId) })) };
    } },
    send: { access: "control", async run(params, signal) {
      const record = resolveTarget(ctx.roster(), params.target, params.kind);
      if (typeof params.text !== "string" || !params.text.trim()) throw new ControlError("invalid", "Write a message to send.");
      if (params.text.length > MAX_CONTROL_TEXT) throw new ControlError("invalid", `Messages are at most ${MAX_CONTROL_TEXT.toLocaleString("en-US")} characters.`);
      const sendId = SendLedger.checked(params.sendId);
      const wait = flag(params.wait, "wait");
      const dryRun = flag(params.dryRun, "dryRun");
      const title = optionalTitle(params.title);
      // GP-41: --task picks which of a bot's conversations the message goes to (new, current, or one by id).
      const task = params.task === undefined ? undefined : typeof params.task === "string" && params.task.trim() ? params.task.trim()
        : (() => { throw new ControlError("invalid", "The task is new, current, or a conversation id."); })();
      if ((task !== undefined || title !== undefined) && record.kind !== "bot") throw new ControlError("invalid", "Only a bot's conversations can be chosen or named.");
      const own = record.kind === "bot" ? [record.bot.conversationId, ...record.bot.threads] : [conversationOf(record)];
      const earlier = sendId ? await sends.find(sendId) : undefined;
      let conversationId = task === undefined || task === "new" ? conversationOf(record)
        : task === "current" ? [...own].sort((a, b) => app.conversation(b).updatedAt - app.conversation(a).updatedAt)[0]!
        : own.includes(task) ? task : (() => { throw new ControlError("not_found", `${describe(record).name} has no conversation ${task}.`); })();
      if (earlier) {
        if (!own.includes(earlier.conversationId)) throw new ControlError("invalid", "This send id was used for another bot or channel.");
        conversationId = earlier.conversationId;
        if (!wait) return { target: describe(record), runId: earlier.runId, status: "duplicate" };
        return { ...outcome(record, await runs.wait(conversationId, earlier.runId, waitOptions(params, signal))), duplicate: true };
      }
      if (dryRun) return { target: describe(record), status: "dry_run", wouldSend: params.text.length, working: working(conversationId), paused: isPaused(record.kind === "bot" ? record.bot : record.channel), ...(task === "new" ? { newConversation: true } : {}) };
      if (task !== "new" && working(conversationId)) throw new ControlError("busy", `${describe(record).name} is already working. Wait for it or stop it first.`);
      let chat = chatOf(record);
      try {
        if (record.kind === "bot" && task === "new") { chat = await app.roster.newThread(record.bot.id); conversationId = chat.thread!; }
        else if (record.kind === "bot" && conversationId !== record.bot.conversationId) chat = { ...chat, thread: conversationId };
        if (title !== undefined) await app.roster.renameThread({ ...chat, thread: conversationId }, title);
      } catch (error) { throw asControlError(error); }
      let conversation;
      try { conversation = await ctx.send(chat, params.text); } catch (error) { throw asControlError(error); }
      const runId = conversation.runs.at(-1)!;
      if (sendId) await sends.remember(sendId, conversationId, runId);
      if (!wait) return { target: describe(record), runId, status: "started", conversationId };
      return { ...outcome(record, await runs.wait(conversationId, runId, waitOptions(params, signal))), conversationId };
    } },
    wait: { access: "read", async run(params, signal) {
      const record = resolveTarget(ctx.roster(), params.target, params.kind);
      const conversationId = conversationOf(record);
      const all = app.conversation(conversationId).runs;
      let runId: string | undefined;
      if (params.runId !== undefined) runId = typeof params.runId === "string" && all.includes(params.runId) ? params.runId : undefined;
      else if (params.since !== undefined) {
        if (typeof params.since !== "number" || !Number.isFinite(params.since)) throw new ControlError("invalid", "since is a time in milliseconds.");
        const since = params.since;
        runId = (await app.history(conversationId)).map(summarizeTurn).find((turn) => turn.at !== null && turn.at >= since)?.runId;
      } else runId = all.at(-1);
      if (!runId) throw new ControlError("not_found", params.runId !== undefined ? "This conversation has no such run." : params.since !== undefined ? "No run started at or after that time." : `${describe(record).name} has no messages yet.`);
      return outcome(record, await runs.wait(conversationId, runId, waitOptions(params, signal)));
    } },
    stop: { access: "control", async run(params) {
      const record = resolveTarget(ctx.roster(), params.target, params.kind);
      const conversationId = conversationOf(record);
      const was = working(conversationId);
      if (was) await app.stop(conversationId);
      return { target: describe(record), stopped: was };
    } },
    export: { access: "read", async run(params) {
      const kind = params.kind ?? (params.target === undefined ? "team" : undefined);
      if (kind === "team") {
        if (params.name !== undefined && typeof params.name !== "string") throw new ControlError("invalid", "The team name must be text.");
        return deps.exportFile({ kind: "team", ...(params.name ? { name: params.name } : {}) });
      }
      const record = resolveTarget(ctx.roster(), params.target, kind);
      return deps.exportFile(record.kind === "bot" ? { kind: "bot", id: record.bot.id } : { kind: "channel", id: record.channel.id });
    } },
    apply: { access: "control", async run(params, signal) {
      if (typeof params.markdown !== "string" || !params.markdown.trim()) throw new ControlError("invalid", "Send the Crew file's text.");
      // GP-41: --wait-idle holds the change until nothing runs (at most the wait limit), then applies it.
      const waitIdleMs = number(params.waitIdleMs, 0, MAX_WAIT_MS, "The wait");
      for (const until = Date.now() + waitIdleMs; waitIdleMs && app.activeRuns().length;) {
        if (Date.now() >= until || signal.aborted) throw new ControlError("busy", "Bots were still working when the wait ended. Nothing was applied.");
        await new Promise((resolve) => setTimeout(resolve, 250));
      }
      return deps.applyFile(params.markdown, { dryRun: flag(params.dryRun, "dryRun"), enableSkills: flag(params.enableSkills, "enableSkills"), prune: flag(params.prune, "prune") });
    } },
    transcript: { access: "read", async run(params) {
      return deps.transcript(chatOf(resolveTarget(ctx.roster(), params.target, params.kind)));
    } },
  };
}

/**
 * The control socket's methods and who may call each. Every method is bounded: text size, page
 * size and wait time.
 */
export function controlApi(deps: ControlDeps): { auth: ControlAuth; handle: ControlHandler } {
  const sends = new SendLedger(deps.ctx);
  const methods: ControlMethods = { ...coreMethods(deps, sends), ...fleetMethods(deps), ...adminMethods(deps), ...resultsMethods(deps), ...jobMethods(deps) };
  return {
    auth: { access: (method) => Object.hasOwn(methods, method) ? methods[method]!.access : undefined, verify: (token) => deps.tokens.verify(token) },
    handle: async (method, params, signal, caller) => {
      const action = Object.hasOwn(methods, method) ? methods[method] : undefined;
      if (!action) throw new ControlError("invalid", `Unknown method "${method}".`);
      try { return await action.run(params, signal, caller); } catch (error) { throw asControlError(error); }
    },
  };
}
