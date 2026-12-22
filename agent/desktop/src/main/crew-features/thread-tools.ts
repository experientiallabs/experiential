import { CREW_FOLDER_ICONS as FOLDER_ICONS, type CrewBot, type CrewChat } from "../../shared.js";
import type { CrewFeatureContext, CrewRunPlan, CrewTool } from "./types.js";

/** A thread that reports back hands at most this much of its answer to the bot that started it. */
export const REPORT_CHARS = 6_000;
const TITLE_MAX = 80;

const object = (properties: Record<string, unknown>, required: string[] = []) => ({ type: "object", properties, required, additionalProperties: false });
function words(value: unknown, label: string, max: number, required = true): string | undefined {
  if (value === undefined || value === null || (typeof value === "string" && !value.trim() && !required)) { if (required) throw new Error(`Give ${label}.`); return undefined; }
  if (typeof value !== "string" || !value.trim()) throw new Error(`${label} must be text.`);
  const trimmed = value.trim();
  if (trimmed.length > max) throw new Error(`${label} is longer than ${max.toLocaleString("en-US")} characters.`);
  return trimmed;
}
function botOf(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewBot {
  const bot = ctx.roster().bots.find((entry) => entry.id === plan.speaker.id);
  if (!bot) throw new Error("This bot is no longer in the roster.");
  return bot;
}
/** One of the bot's threads (never its main conversation), this one when `id` is absent. */
function threadOf(bot: CrewBot, id: string): CrewChat {
  if (id === bot.conversationId) throw new Error("That is your main thread. Folders and Done are for your other threads.");
  if (!bot.threads.includes(id)) throw new Error(`${id} is not one of your threads. Call list_threads for their ids.`);
  return { kind: "bot", id: bot.id, thread: id };
}

/**
 * start_thread in a bot's own chat: a new thread of the bot for a separate piece of work, on its
 * model or another one. With `report_back` the call waits for the thread's answer and returns it here.
 */
function startThread(plan: CrewRunPlan, ctx: CrewFeatureContext, started: Set<string>): CrewTool {
  return {
    name: "start_thread",
    description: "Start a new thread of yours for a separate piece of work: it gets `message` as its first message. "
      + "`model` runs it on another model id (from list_models). With report_back the thread's answer comes back to you here when it finishes; "
      + "otherwise it runs on its own and the person reads it in the sidebar.",
    parameters: object({
      title: { type: "string", description: `The thread's title, at most ${TITLE_MAX} characters.` },
      message: { type: "string", description: "The work for the thread, as you would write it to yourself." },
      model: { type: "string", description: "A model id from list_models; your own model when absent." },
      report_back: { type: "boolean", description: "Wait for the thread's answer and get it back here." },
    }, ["title", "message"]),
    approval: "never",
    run: async (args, { signal }) => {
      const title = words(args.title, "title", TITLE_MAX)!.replace(/\s+/g, " ");
      const message = words(args.message, "message", 8_000)!;
      const model = words(args.model, "model", 512, false);
      if (model && !(await ctx.app.models()).some((entry) => entry.id === model)) throw new Error(`${model} is not a model you can use. Call list_models for the ids.`);
      if (args.report_back !== undefined && typeof args.report_back !== "boolean") throw new Error("report_back must be true or false.");
      const chat = await ctx.app.newThread(plan.speaker.id);
      const conversationId = chat.thread;
      if (!conversationId) throw new Error("The new thread has no conversation.");
      await ctx.app.renameConversation(conversationId, title);
      if (args.report_back !== true) {
        await ctx.send(chat, message, undefined, model ? { model } : undefined);
        return `Started the thread "${title}" (id ${conversationId}). It runs on its own; the person reads it in the sidebar.`;
      }
      // A thread that reports back cannot start one of its own that waits on it in turn.
      started.add(conversationId);
      const stop = new AbortController();
      const forward = () => stop.abort(signal.reason);
      signal.addEventListener("abort", forward, { once: true });
      const done = ctx.app.waitForRun(conversationId, stop.signal);
      try {
        await ctx.send(chat, message, undefined, model ? { model } : undefined);
        const result = await done;
        const answer = result.text.trim() || "No answer.";
        const cut = answer.length > REPORT_CHARS ? `${answer.slice(0, REPORT_CHARS - 1)}…` : answer;
        return `The thread "${title}" (id ${conversationId}) ${result.status === "complete" ? "finished" : `ended (${result.status})`}:\n\n${cut}`;
      } catch (error) {
        stop.abort();
        void done.catch(() => {});
        throw error;
      } finally { signal.removeEventListener("abort", forward); }
    },
  };
}

/** close_thread in a bot's own chat: marks a thread done, so it leaves the open list until something new happens in it. */
function closeThread(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool {
  return {
    name: "close_thread",
    description: "Mark one of your threads done (this one when thread_id is absent) once its work is finished. It leaves the open list; a new message brings it back.",
    parameters: object({ thread_id: { type: "string", description: "One of your threads from list_threads." } }),
    approval: "never",
    run: async (args) => {
      const bot = botOf(plan, ctx);
      const id = words(args.thread_id, "thread_id", 200, false) ?? plan.conversationId;
      await ctx.app.threadFolders.setMeta(threadOf(bot, id), { done: true });
      return id === plan.conversationId ? "This thread is marked done." : `Thread ${id} is marked done.`;
    },
  };
}

/** chat_folders: list the bot's thread folders, make one, or move a thread into one (or out of every folder). */
function chatFolders(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool {
  return {
    name: "chat_folders",
    description: "Your thread folders in the sidebar. list: folders with their ids and threads. create: a new folder (name, optional icon). "
      + "move: put a thread (thread_id, this thread when absent) into folder_id, or out of every folder when folder_id is \"none\".",
    parameters: object({
      action: { type: "string", enum: ["list", "create", "move"] },
      name: { type: "string", description: "For create: the folder's name." },
      icon: { type: "string", enum: [...FOLDER_ICONS], description: "For create: its icon." },
      folder_id: { type: "string", description: "For move: a folder id from list, or \"none\"." },
      thread_id: { type: "string", description: "For move: one of your threads; this thread when absent." },
    }, ["action"]),
    approval: "never",
    run: async (args) => {
      const bot = botOf(plan, ctx);
      switch (args.action) {
        case "list": {
          if (!bot.folders.length) return "You have no folders yet. Create one with action create.";
          return bot.folders.map((folder) => {
            const threads = bot.threads.filter((id) => bot.threadMeta[id]?.folder === folder.id);
            return `${folder.name} (id ${folder.id}): ${threads.length ? threads.join(", ") : "no threads"}`;
          }).join("\n");
        }
        case "create": {
          const name = words(args.name, "name", 40)!;
          const icon = typeof args.icon === "string" && (FOLDER_ICONS as readonly string[]).includes(args.icon) ? args.icon : "folder";
          const existing = bot.folders.find((folder) => folder.name.toLowerCase() === name.toLowerCase());
          if (existing) return `You already have the folder ${existing.name} (id ${existing.id}).`;
          const saved = await ctx.app.threadFolders.save(bot.id, { name, icon });
          return `Created the folder ${saved.name} (id ${saved.id}).`;
        }
        case "move": {
          const id = words(args.thread_id, "thread_id", 200, false) ?? plan.conversationId;
          const target = words(args.folder_id, "folder_id", 200)!;
          const folder = target === "none" ? null : bot.folders.find((entry) => entry.id === target || entry.name.toLowerCase() === target.toLowerCase());
          if (folder === undefined) throw new Error(`There is no folder ${target}. Call chat_folders with action list.`);
          await ctx.app.threadFolders.setMeta(threadOf(bot, id), { folder: folder?.id ?? null });
          return folder ? `Moved the thread into ${folder.name}.` : "Took the thread out of its folder.";
        }
        default: throw new Error("Use one of: list, create, move.");
      }
    },
  };
}

/** Tools for a bot's own chat (not a channel's): threads it starts, closes and files. */
export function botThreadTools(plan: CrewRunPlan, ctx: CrewFeatureContext, reporting: Set<string>): CrewTool[] {
  return [...(reporting.has(plan.conversationId) ? [] : [startThread(plan, ctx, reporting)]), closeThread(plan, ctx), chatFolders(plan, ctx)];
}
