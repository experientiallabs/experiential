import type { CrewBot, CrewRoster } from "../../shared.js";
import { ControlError } from "./control.js";
import { describe, flag, resolveTarget, type ControlDeps, type ControlMethods, type Record_ } from "./control-target.js";
import { jobParts } from "./runs.js";
import { summarizeTurn } from "./transcript.js";

/** Every conversation of a bot (main first) or a channel's own. */
const conversationsOf = (record: Record_) => record.kind === "bot" ? [record.bot.conversationId, ...record.bot.threads] : [record.channel.conversationId];

/**
 * GP-41: a bot's threads archived, restored and cleared, and one job (a run with the teammates it
 * handed work to) read by its run id.
 */
export function jobMethods(deps: ControlDeps): ControlMethods {
  const { ctx } = deps;
  const app = ctx.app;
  const botOf = (target: unknown) => (resolveTarget(ctx.roster(), target, "bot") as { bot: CrewBot }).bot;
  const threadOf = (bot: CrewBot, id: unknown) => {
    if (typeof id !== "string" || !bot.threads.includes(id)) throw new ControlError("not_found", `${bot.name} has no other thread ${String(id)}. Its main conversation cannot be archived.`);
    return id;
  };
  return {
    "threads.archive": { access: "control", async run(params) {
      const bot = botOf(params.target);
      const thread = threadOf(bot, params.thread);
      const archived = flag(params.archived, "archived");
      await app.roster.archiveThread({ kind: "bot", id: bot.id, thread }, archived);
      return { bot: { id: bot.id, name: bot.name }, thread, archived };
    } },
    "threads.clear": { access: "control", async run(params) {
      const bot = botOf(params.target);
      // Only archived threads go: the person put them aside, and the main conversation always stays.
      const archived = bot.threads.filter((id) => app.conversation(id).archived === true);
      const busy = archived.filter((id) => app.activeRuns().some((run) => run.conversationId === id));
      if (busy.length) throw new ControlError("busy", `${busy.length} of ${bot.name}'s archived threads are working. Stop them first.`);
      const listed = archived.map((id) => ({ id, title: app.conversation(id).title }));
      if (flag(params.dryRun, "dryRun")) return { bot: { id: bot.id, name: bot.name }, dryRun: true, wouldDelete: listed };
      for (const id of archived) await app.roster.deleteThread({ kind: "bot", id: bot.id, thread: id }, true);
      return { bot: { id: bot.id, name: bot.name }, deleted: listed };
    } },
    job: { access: "read", async run(params) {
      if (typeof params.runId !== "string" || !params.runId) throw new ControlError("invalid", "Name the run id.");
      const roster: CrewRoster = ctx.roster();
      const records: Record_[] = [...roster.bots.map((bot) => ({ kind: "bot" as const, bot })), ...roster.channels.map((channel) => ({ kind: "channel" as const, channel }))];
      for (const record of records) {
        for (const conversationId of conversationsOf(record)) {
          if (!app.conversation(conversationId).runs.includes(params.runId)) continue;
          const turn = (await app.history(conversationId)).find((entry) => entry.id === params.runId);
          if (!turn) continue;
          const summary = summarizeTurn(turn);
          return { target: describe(record), conversationId, runId: params.runId, status: summary.status, prompt: summary.prompt, reply: summary.reply,
            ...(summary.error ? { error: summary.error } : {}), credits: summary.credits, teammates: jobParts(turn) };
        }
      }
      throw new ControlError("not_found", `No run ${params.runId} in any bot's or channel's conversations.`);
    } },
  };
}
