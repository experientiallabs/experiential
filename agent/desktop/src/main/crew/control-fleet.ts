import { crewColors, crewEfforts, type CrewBot, type CrewChangeOrigin, type CrewChannel, type CrewEffort, type CrewRoster } from "../../shared.js";
import { ControlError, type ControlCaller } from "./control.js";
import { isPaused, setPaused } from "./control-holds.js";
import {
  chatOf, conversationOf, describe, flag, number, optionalText, recordOf, resolveTarget, resolveTargets,
  type ControlDeps, type ControlMethods, type Record_,
} from "./control-target.js";
import { jobParts } from "./runs.js";
import { summarizeTurn } from "./transcript.js";

/** The state words of `status`, most urgent first. */
export type ChatState = "working" | "waiting_on_you" | "paused" | "failed" | "idle";
const MAX_SEARCH = 100;
const SNIPPET = 240;
/** Who made a change through the command line or MCP, as a bot's History names it: the person, or the bot whose run holds the key. */
const controlOrigin = (caller: ControlCaller): CrewChangeOrigin => ({ by: caller.token?.botId ?? "you", via: "control" });

/**
 * Managing the roster from scripts and MCP clients: status, bot and channel details, create,
 * change, delete, pause and resume, model changes, interrupts, conversations and search. Each
 * changing method takes `dryRun` and changes nothing with it. Bots never get permissions,
 * credentials or approvals from here.
 */
export function fleetMethods(deps: ControlDeps): ControlMethods {
  const { ctx } = deps;
  const app = ctx.app;
  const working = (conversationId: string) => app.activeRuns().some((run) => run.conversationId === conversationId);
  const nameOf = (roster: CrewRoster, id: string) => roster.bots.find((bot) => bot.id === id)?.name ?? "";

  async function stateOf(record: Record_): Promise<{ state: ChatState; detail?: string }> {
    const conversationId = conversationOf(record);
    const approvals = app.approvals(conversationId);
    if (approvals.length) return { state: "waiting_on_you", detail: `approve ${approvals[0]!.tool}` };
    if (working(conversationId)) return { state: "working" };
    if (isPaused(recordOf(record))) return { state: "paused" };
    const last = (await app.history(conversationId).catch(() => [])).at(-1);
    const summary = last ? summarizeTurn(last) : null;
    if (summary?.question) return { state: "waiting_on_you", detail: summary.question.text.slice(0, 120) };
    if (summary && ["error", "limit"].includes(summary.status)) return { state: "failed", detail: summary.error?.slice(0, 160) ?? summary.status };
    return { state: "idle" };
  }

  async function checkedModel(value: unknown): Promise<string> {
    if (typeof value !== "string" || !value.trim()) throw new ControlError("invalid", "Name a model. Run exp-code crew models to see them.");
    const models = await app.models();
    if (!models.length) throw new ControlError("unavailable", "The Crew app is signed out, so it cannot check models. Sign in in the app.");
    const wanted = value.trim().replace(/^experiential\//, "");
    if (!models.some((model) => model.id === wanted)) throw new ControlError("invalid", `${wanted} is not a model this account can use. Run exp-code crew models.`);
    return wanted;
  }

  const botView = async (bot: CrewBot) => {
    const roster = ctx.roster();
    const conversation = app.conversation(bot.conversationId);
    const models = await app.models().catch(() => []);
    const model = models.find((entry) => entry.id === bot.model);
    return {
      id: bot.id, name: bot.name, role: bot.role, personality: bot.personality, model: bot.model,
      ...(model?.resolvesTo ? { modelResolvesTo: model.resolvesTo.name ?? model.resolvesTo.id } : {}),
      color: bot.color, hidden: bot.hidden, pinned: bot.pinned, paused: isPaused(bot), ...(await stateOf({ kind: "bot", bot })),
      crewControl: deps.tokens.botControl().includes(bot.id),
      channels: roster.channels.filter((channel) => channel.leadId === bot.id || channel.memberIds.includes(bot.id)).map((channel) => ({ id: channel.id, name: channel.name, lead: channel.leadId === bot.id })),
      conversations: [{ id: conversation.id, title: conversation.title, runs: conversation.runs.length, updatedAt: conversation.updatedAt, current: true }],
    };
  };

  return {
    status: { access: "read", async run() {
      const roster = ctx.roster();
      const entries = await Promise.all([...roster.bots.map((bot) => ({ kind: "bot" as const, bot })), ...roster.channels.map((channel) => ({ kind: "channel" as const, channel }))]
        .map(async (record: Record_) => ({ ...describe(record), ...(record.kind === "bot" ? { model: record.bot.model, role: record.bot.role } : { lead: nameOf(roster, record.channel.leadId) }), ...(await stateOf(record)) })));
      return { running: app.activeRuns().length, entries };
    } },
    "bots.get": { access: "read", async run(params) {
      const record = resolveTarget(ctx.roster(), params.target, "bot");
      return botView((record as { bot: CrewBot }).bot);
    } },
    threads: { access: "read", async run(params) {
      // A bot's main conversation first, then its other threads; a channel lists its own.
      const record = resolveTarget(ctx.roster(), params.target, params.kind);
      const ids = record.kind === "bot" ? [record.bot.conversationId, ...record.bot.threads] : [conversationOf(record)];
      return { target: describe(record), threads: ids.map((id, index) => {
        const conversation = app.conversation(id);
        return { id, title: conversation.title, runs: conversation.runs.length, updatedAt: conversation.updatedAt, working: working(id), current: index === 0, archived: conversation.archived === true };
      }) };
    } },
    "bots.create": { access: "control", async run(params) {
      const name = optionalText(params.name, "The name", 40);
      if (!name?.trim()) throw new ControlError("invalid", "Name the new bot.");
      const color = params.color ?? crewColors[ctx.roster().bots.length % crewColors.length];
      if (!crewColors.includes(color as CrewBot["color"])) throw new ControlError("invalid", `The color is one of ${crewColors.join(", ")}.`);
      const models = await app.models();
      const model = params.model === undefined ? models[0]?.id : await checkedModel(params.model);
      if (!model) throw new ControlError("unavailable", "The Crew app is signed out, so there is no model to give the bot. Sign in in the app.");
      const effort = checkedEffort(params.effort);
      const draft = { name: name.trim(), role: optionalText(params.role, "The role", 80) ?? "", personality: optionalText(params.personality, "The personality", 4000) ?? "", model, color,
        ...(effort !== undefined ? { settings: { reasoningEffort: effort } } : {}) };
      if (flag(params.dryRun, "dryRun")) return { dryRun: true, bot: draft };
      const bot = await app.roster.saveBot(null, draft);
      return { bot: await botView(bot) };
    } },
    "bots.update": { access: "control", async run(params, _signal, caller) {
      const { bot } = resolveTarget(ctx.roster(), params.target, "bot") as { bot: CrewBot };
      const draft = { name: optionalText(params.name, "The name", 40) ?? bot.name, role: optionalText(params.role, "The role", 80) ?? bot.role,
        personality: optionalText(params.personality, "The personality", 4000) ?? bot.personality, model: bot.model, color: bot.color };
      if (params.color !== undefined) {
        if (!crewColors.includes(params.color as CrewBot["color"])) throw new ControlError("invalid", `The color is one of ${crewColors.join(", ")}.`);
        draft.color = params.color as CrewBot["color"];
      }
      if (flag(params.dryRun, "dryRun")) return { dryRun: true, bot: { id: bot.id, ...draft } };
      return { bot: await botView(await app.roster.saveBot(bot.id, draft, controlOrigin(caller))) };
    } },
    "bots.setModel": { access: "control", async run(params, _signal, caller) {
      const { bot } = resolveTarget(ctx.roster(), params.target, "bot") as { bot: CrewBot };
      const model = params.model === undefined && params.effort !== undefined ? bot.model : await checkedModel(params.model);
      const effort = checkedEffort(params.effort);
      if (working(bot.conversationId)) throw new ControlError("busy", `${bot.name} is working. Change its model when it is idle.`);
      const efforts = effort !== undefined ? { fromEffort: bot.settings.reasoningEffort, toEffort: effort } : {};
      if (flag(params.dryRun, "dryRun")) return { dryRun: true, bot: { id: bot.id, name: bot.name }, from: bot.model, to: model, ...efforts };
      await app.roster.saveBot(bot.id, { name: bot.name, role: bot.role, personality: bot.personality, model, color: bot.color,
        ...(effort !== undefined ? { settings: { reasoningEffort: effort } } : {}) }, controlOrigin(caller));
      return { bot: { id: bot.id, name: bot.name }, from: bot.model, to: model, ...efforts };
    } },
    "bots.delete": { access: "control", async run(params) {
      const records = resolveTargets(ctx.roster(), params, "bot") as { kind: "bot"; bot: CrewBot }[];
      const busy = records.filter((record) => working(record.bot.conversationId));
      if (busy.length) throw new ControlError("busy", `${busy.map((record) => record.bot.name).join(", ")} ${busy.length === 1 ? "is" : "are"} working. Stop ${busy.length === 1 ? "it" : "them"} first.`);
      const roster = ctx.roster();
      const leads = records.filter((record) => roster.channels.some((channel) => channel.leadId === record.bot.id));
      if (leads.length) throw new ControlError("invalid", `${leads.map((record) => record.bot.name).join(", ")} ${leads.length === 1 ? "leads" : "lead"} a channel. Choose another lead or delete the channel first.`);
      const names = records.map((record) => describe(record));
      if (flag(params.dryRun, "dryRun")) return { dryRun: true, wouldDelete: names };
      const deleted: typeof names = [];
      for (const record of records) {
        await app.roster.removeBot(record.bot.id, true);
        deleted.push(describe(record));
      }
      return { deleted };
    } },
    "channels.delete": { access: "control", async run(params) {
      const records = resolveTargets(ctx.roster(), params, "channel") as { kind: "channel"; channel: CrewChannel }[];
      const busy = records.filter((record) => working(record.channel.conversationId));
      if (busy.length) throw new ControlError("busy", `${busy.map((record) => record.channel.name).join(", ")} ${busy.length === 1 ? "is" : "are"} working. Stop ${busy.length === 1 ? "it" : "them"} first.`);
      if (flag(params.dryRun, "dryRun")) return { dryRun: true, wouldDelete: records.map(describe) };
      for (const record of records) await app.roster.removeChannel(record.channel.id, true);
      return { deleted: records.map(describe) };
    } },
    hold: { access: "control", async run(params) {
      const kind = params.kind === "bot" || params.kind === "channel" ? params.kind : params.kind === undefined ? undefined : (() => { throw new ControlError("invalid", "The kind is bot or channel."); })();
      const paused = flag(params.paused, "paused");
      const records = resolveTargets(ctx.roster(), params, kind);
      const changing = records.filter((record) => isPaused(recordOf(record)) !== paused);
      if (flag(params.dryRun, "dryRun")) return { dryRun: true, paused, wouldChange: changing.map(describe), unchanged: records.length - changing.length };
      for (const record of changing) await setPaused(ctx, chatOf(record), paused);
      return { paused, changed: changing.map(describe), unchanged: records.length - changing.length };
    } },
    "channels.create": { access: "control", async run(params) {
      const roster = ctx.roster();
      const name = optionalText(params.name, "The name", 60);
      if (!name?.trim()) throw new ControlError("invalid", "Name the new channel.");
      if (!Array.isArray(params.members) || !params.members.length) throw new ControlError("invalid", "Name the channel's members (at least one besides the lead).");
      const members = params.members.map((member) => (resolveTarget(roster, member, "bot") as { bot: CrewBot }).bot.id);
      const leadId = params.lead === undefined ? members[0]! : (resolveTarget(roster, params.lead, "bot") as { bot: CrewBot }).bot.id;
      const draft = { name: name.trim(), leadId, memberIds: members.filter((id) => id !== leadId), responder: params.responder ?? "lead", instructions: optionalText(params.instructions, "The instructions", 4000) ?? "", folder: { kind: "private" } };
      if (flag(params.dryRun, "dryRun")) return { dryRun: true, channel: { ...draft, lead: nameOf(roster, leadId), members: draft.memberIds.map((id) => nameOf(roster, id)) } };
      const channel = await app.roster.saveChannel(null, draft);
      return { channel: { id: channel.id, name: channel.name, lead: nameOf(ctx.roster(), channel.leadId), members: channel.memberIds.map((id) => nameOf(ctx.roster(), id)), responder: channel.responder } };
    } },
    "channels.update": { access: "control", async run(params) {
      const roster = ctx.roster();
      const { channel } = resolveTarget(roster, params.target, "channel") as { channel: CrewChannel };
      const members = params.members === undefined ? channel.memberIds
        : Array.isArray(params.members) ? params.members.map((member) => (resolveTarget(roster, member, "bot") as { bot: CrewBot }).bot.id) : (() => { throw new ControlError("invalid", "members is a list of bot names."); })();
      const leadId = params.lead === undefined ? channel.leadId : (resolveTarget(roster, params.lead, "bot") as { bot: CrewBot }).bot.id;
      const draft = { name: optionalText(params.name, "The name", 60) ?? channel.name, leadId, memberIds: members.filter((id) => id !== leadId),
        responder: params.responder ?? channel.responder, instructions: optionalText(params.instructions, "The instructions", 4000) ?? channel.instructions, folder: channel.folder };
      if (flag(params.dryRun, "dryRun")) return { dryRun: true, channel: { id: channel.id, ...draft } };
      const saved = await app.roster.saveChannel(channel.id, draft);
      return { channel: { id: saved.id, name: saved.name, lead: nameOf(ctx.roster(), saved.leadId), members: saved.memberIds.map((id) => nameOf(ctx.roster(), id)), responder: saved.responder } };
    } },
    interrupt: { access: "control", async run(params) {
      const record = resolveTarget(ctx.roster(), params.target, params.kind);
      const conversationId = conversationOf(record);
      const run = app.activeRuns().find((entry) => entry.conversationId === conversationId);
      const turn = run ? (await app.history(conversationId)).find((entry) => entry.id === run.runId) : undefined;
      // Teammates are subagents of the lead's run: they always stop with it. --tree names them.
      const teammates = flag(params.tree, "tree") && turn ? jobParts(turn).filter((part) => part.status === "running").map((part) => part.agent) : [];
      if (flag(params.dryRun, "dryRun")) return { dryRun: true, target: describe(record), wouldStop: !!run, teammates };
      if (run) await app.stop(conversationId);
      return { target: describe(record), stopped: !!run, ...(run ? { runId: run.runId } : {}), teammates };
    } },
    search: { access: "read", async run(params) {
      if (typeof params.query !== "string" || params.query.trim().length < 2 || params.query.length > 200) throw new ControlError("invalid", "Search for 2 to 200 characters.");
      const query = params.query.trim().toLowerCase();
      const limit = number(params.limit, 40, MAX_SEARCH, "The limit") || 40;
      const roster = ctx.roster();
      const scope: Record_[] = params.target !== undefined ? [resolveTarget(roster, params.target, params.kind)]
        : [...roster.bots.map((bot) => ({ kind: "bot" as const, bot })), ...roster.channels.map((channel) => ({ kind: "channel" as const, channel }))];
      const hits: { target: ReturnType<typeof describe>; runId: string; at: number | null; field: "prompt" | "reply"; snippet: string }[] = [];
      const snippet = (text: string, at: number) => `${at > 80 ? "..." : ""}${text.slice(Math.max(0, at - 80), at + SNIPPET - 80).replace(/\s+/g, " ")}${at + SNIPPET - 80 < text.length ? "..." : ""}`;
      for (const record of scope) {
        const turns = (await app.history(conversationOf(record)).catch(() => [])).map(summarizeTurn).reverse();
        for (const turn of turns) {
          for (const field of ["reply", "prompt"] as const) {
            const at = turn[field].toLowerCase().indexOf(query);
            if (at >= 0) hits.push({ target: describe(record), runId: turn.runId, at: turn.at, field, snippet: snippet(turn[field], at) });
          }
        }
      }
      hits.sort((a, b) => (b.at ?? 0) - (a.at ?? 0));
      return { query: params.query.trim(), hits: hits.slice(0, limit), more: hits.length > limit };
    } },
    crewControl: { access: "control", async run(params, _signal, caller) {
      if (caller.token?.origin === "bot") throw new ControlError("forbidden", "A bot cannot change which bots may control Crew.");
      const { bot } = resolveTarget(ctx.roster(), params.target, "bot") as { bot: CrewBot };
      const allowed = flag(params.allowed, "allowed");
      await deps.tokens.setBotControl(bot.id, allowed);
      return { bot: { id: bot.id, name: bot.name }, crewControl: allowed };
    } },
  };
}

/** GP-41: --effort, one of the efforts a bot can ask for, or "default" (null: left to the model); undefined when absent. */
function checkedEffort(value: unknown): CrewEffort | null | undefined {
  if (value === undefined) return undefined;
  if (value === "default") return null;
  if (typeof value !== "string" || !(crewEfforts as readonly string[]).includes(value)) throw new ControlError("invalid", `The effort is default or one of ${crewEfforts.join(", ")}.`);
  return value as CrewEffort;
}
