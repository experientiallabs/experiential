import type { CrewBot, CrewChat } from "../../shared.js";
import { botThreadTools } from "./thread-tools.js";
import { defineCrewFeature, type CrewFeatureContext, type CrewRunPlan, type CrewTool } from "./types.js";
import { decidePlan, MAX_PARALLEL, plansOf, proposePlan, runPooled, saveParallel, savedParallel, type SwarmPlan } from "./swarm-plans.js";

/** What the chat's swarm card calls: the plans waiting in a conversation, and Run or Cancel on one. */
export interface ThreadsApi {
  plans(conversationId: string): Promise<SwarmPlan[]>;
  decide(id: string, decision: { run: boolean; items?: string[]; instructions?: string; parallel?: number }): Promise<void>;
}
/** How many parts run at once when the person has not chosen. */
const DEFAULT_PARALLEL = 3;

export const MAX_TITLE = 80;
export const SWARM_MIN = 2;
export const SWARM_MAX = 8;
/** Each swarm part's answer is cut to this many characters in the merged result. */
export const SWARM_PART_CHARS = 4_000;
export const MODEL_LIST_MAX = 30;
const HEADLINE_MAX = 120;

const object = (properties: Record<string, unknown>, required: string[] = []) =>
  ({ type: "object", properties, required, additionalProperties: false });

function text(args: Record<string, unknown>, key: string, max: number, required = true): string | undefined {
  const value = args[key];
  if (value === undefined || value === null) { if (required) throw new Error(`Give ${key}.`); return undefined; }
  if (typeof value !== "string") throw new Error(`${key} must be text.`);
  const trimmed = value.trim();
  if (!trimmed) { if (required) throw new Error(`${key} is empty.`); return undefined; }
  if (trimmed.length > max) throw new Error(`${key} is longer than ${max} characters.`);
  return trimmed;
}

export const cut = (value: string, max: number) => value.length > max ? `${value.slice(0, max - 1)}…` : value;

/** The bot that runs this plan, as the roster has it now. */
function botOf(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewBot {
  const bot = ctx.roster().bots.find((entry) => entry.id === plan.speaker.id);
  if (!bot) throw new Error("This bot is no longer in the roster.");
  return bot;
}

/** A bot's conversations: its main one first, then its threads. */
const conversationsOf = (bot: CrewBot) => [bot.conversationId, ...bot.threads.filter((id) => id !== bot.conversationId)];

const threadChat = (bot: CrewBot, conversationId: string): CrewChat =>
  conversationId === bot.conversationId ? { kind: "bot", id: bot.id } : { kind: "bot", id: bot.id, thread: conversationId };

function renameThread(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool {
  return {
    name: "rename_thread",
    description: "Rename the thread you are in so the sidebar says what it is about, such as \"Acme: carousel design\". "
      + "Use it only when the person asks you to, or when the thread's title is just the cut start of its first message. "
      + "Never rename a thread the person named themselves.",
    parameters: object({ title: { type: "string", description: `The new title, at most ${MAX_TITLE} characters.` } }, ["title"]),
    approval: "never",
    run: async (args) => {
      if (plan.chat.kind !== "bot") throw new Error("A channel's name is set by the person, not by a bot.");
      const title = text(args, "title", MAX_TITLE)!.replace(/\s+/g, " ");
      await ctx.app.renameConversation(plan.conversationId, title);
      return `Renamed this thread to "${title}".`;
    },
  };
}

function setMainThread(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool {
  return {
    name: "set_main_thread",
    description: "Make this thread (or the thread_id you give, from list_threads) your main thread: where your automations and briefs report. "
      + "Only when the person or your instructions ask. A bot always has a main thread, so clear only explains how to move it.",
    parameters: object({
      thread_id: { type: "string", description: "One of your threads; this thread when left out." },
      clear: { type: "boolean", description: "Ask to clear the main thread instead." },
    }),
    approval: "never",
    run: async (args) => {
      if (args.clear !== undefined && typeof args.clear !== "boolean") throw new Error("clear must be true or false.");
      if (args.clear === true) return "A bot always has a main thread. Set another thread as main instead.";
      const bot = botOf(plan, ctx);
      const id = text(args, "thread_id", 200, false) ?? plan.conversationId;
      if (!conversationsOf(bot).includes(id)) throw new Error(`${id} is not one of your threads. Call list_threads for their ids.`);
      if (id === bot.conversationId) return "That is already your main thread.";
      await ctx.app.setMainThread(threadChat(bot, id));
      return id === plan.conversationId ? "This thread is now your main thread." : `Thread ${id} is now your main thread.`;
    },
  };
}

function listThreads(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool {
  return {
    name: "list_threads",
    description: "List your threads with their ids (for set_main_thread): your main thread first, the one you are in marked.",
    parameters: object({}),
    readOnly: true,
    approval: "never",
    run: () => {
      const bot = botOf(plan, ctx);
      return conversationsOf(bot).map((id) => {
        const marks = [id === bot.conversationId ? "main" : "", id === plan.conversationId ? "this thread" : ""].filter(Boolean);
        return marks.length ? `${id} (${marks.join(", ")})` : id;
      }).join("\n");
    },
  };
}

/** The message each swarm part's thread receives. */
export function swarmPrompt(task: string, instructions: string, item: string, index: number, count: number): string {
  return `You do one part (${index + 1} of ${count}) of a larger job that runs in parallel threads.\n\n`
    + `Job: ${task}\n\nInstructions for every part:\n${instructions}\n\nYour part:\n${item}\n\n`
    + "Do only your part and answer with its result.";
}

/** One swarm part as the chat's swarm card shows it. */
export interface SwarmPart { item: string; conversationId?: string; status: "starting" | "working" | "done" | "failed" }
/** What the "swarm" event tells the card: the parts of the swarm running in a conversation. */
export interface SwarmProgress { conversationId: string; task: string; botId: string; parallel: number; parts: SwarmPart[] }

function swarm(plan: CrewRunPlan, ctx: CrewFeatureContext, started: Set<string>): CrewTool {
  return {
    name: "swarm",
    description: "Run many independent parts of one job in parallel threads of yours and get one merged result back here. "
      + "Use it when the person asks for a swarm, or a request is clearly many independent items. "
      + `Give ${SWARM_MIN} to ${SWARM_MAX} items; each must make sense alone with the shared instructions.`,
    parameters: object({
      task: { type: "string", description: "The whole job, in one or two sentences." },
      instructions: { type: "string", description: "What every part must do and how to answer." },
      items: { type: "array", items: { type: "string" }, minItems: SWARM_MIN, maxItems: SWARM_MAX, description: "One entry per part." },
    }, ["task", "instructions", "items"]),
    // The card's Run, Edit and Cancel are the approval: nothing starts until the person runs it.
    approval: "never",
    run: async (args, { signal }) => {
      const task = text(args, "task", 2_000)!;
      const proposed = checkedParts(args.items, text(args, "instructions", 8_000)!);
      const botId = plan.speaker.id;
      const { decision } = await proposePlan(ctx, { conversationId: plan.conversationId, botId, task, instructions: proposed.instructions, items: proposed.items,
        parallel: await savedParallel(ctx, botId, DEFAULT_PARALLEL) }, signal);
      if (!decision.run) throw new Error("The person cancelled the swarm. Ask what they would like instead.");
      // Run as the person left it: their parts, their instructions, how many at once (kept for next time).
      const { items, instructions } = checkedParts(decision.items ?? proposed.items, typeof decision.instructions === "string" && decision.instructions.trim() ? decision.instructions.trim() : proposed.instructions);
      const parallel = typeof decision.parallel === "number" && Number.isInteger(decision.parallel) && decision.parallel >= 1 && decision.parallel <= MAX_PARALLEL
        ? decision.parallel : DEFAULT_PARALLEL;
      await saveParallel(ctx, botId, parallel);
      // The chat's swarm card follows each part: its thread, then whether it finished.
      const progress: SwarmPart[] = items.map((item) => ({ item, status: "starting" }));
      const report = () => ctx.emit("swarm", { conversationId: plan.conversationId, task, botId, parallel, parts: progress.map((part) => ({ ...part })) } satisfies SwarmProgress);
      report();
      const parts = await runPooled(items.map((item, index) => async () => {
        const chat = await ctx.app.newThread(botId);
        const conversationId = chat.thread ?? ctx.roster().bots.find((bot) => bot.id === botId)?.conversationId;
        if (!conversationId) throw new Error("The new thread has no conversation.");
        started.add(conversationId);
        progress[index] = { item, conversationId, status: "working" };
        report();
        // Wait from before the send, so a run that ends quickly is not missed.
        const stop = new AbortController();
        const forward = () => stop.abort(signal.reason);
        signal.addEventListener("abort", forward, { once: true });
        const done = ctx.app.waitForRun(conversationId, stop.signal);
        try {
          await ctx.send(chat, swarmPrompt(task, instructions, item, index, items.length));
          const result = await done;
          progress[index] = { ...progress[index]!, status: result.status === "complete" ? "done" : "failed" };
          report();
          return result;
        } catch (error) {
          stop.abort();
          void done.catch(() => {});
          progress[index] = { ...progress[index]!, status: "failed" };
          report();
          throw error;
        } finally { signal.removeEventListener("abort", forward); }
      }), parallel);
      if (signal.aborted) throw new Error("The swarm was stopped.");
      return parts.map((part, index) => {
        const answer = part.status === "fulfilled"
          ? (part.value.status === "complete" ? "" : `(Ended: ${part.value.status})\n`) + (part.value.text.trim() || "No answer.")
          : `Failed: ${(part.reason as Error)?.message ?? String(part.reason)}`;
        return `## ${index + 1}. ${cut(items[index]!.replace(/\s+/g, " "), 100)}\n\n${cut(answer, SWARM_PART_CHARS)}`;
      }).join("\n\n");
    },
  };
}

/** A swarm's parts and shared instructions, checked: 2 to 8 non-empty parts of at most 4,000 characters. */
function checkedParts(raw: unknown, instructions: string): { items: string[]; instructions: string } {
  if (!Array.isArray(raw) || raw.some((item) => typeof item !== "string" || !item.trim())) throw new Error("items must be a list of non-empty texts.");
  const items = (raw as string[]).map((item) => item.trim());
  if (items.length < SWARM_MIN || items.length > SWARM_MAX) throw new Error(`Give ${SWARM_MIN} to ${SWARM_MAX} items.`);
  if (items.some((item) => item.length > 4_000)) throw new Error("Each item must be at most 4,000 characters.");
  if (instructions.length > 8_000) throw new Error("The instructions are longer than 8,000 characters.");
  return { items, instructions };
}

function listModels(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool {
  return {
    name: "list_models",
    description: `The model ids you can use, with their names; an alias shows the model it serves now. Yours is marked current. `
      + `search filters by words. At most ${MODEL_LIST_MAX} are listed; the last line says how many more match. Copy ids exactly.`,
    parameters: object({ search: { type: "string", description: "Words every listed model's id or name contains." } }),
    readOnly: true,
    approval: "never",
    run: async (args) => {
      const words = (text(args, "search", 200, false) ?? "").toLowerCase().split(/\s+/).filter(Boolean);
      const current = plan.chat.kind === "bot" ? plan.speaker.model : null;
      const found = (await ctx.app.models()).filter((model) => {
        const haystack = [model.id, model.name, model.resolvesTo?.id, model.resolvesTo?.name].filter(Boolean).join(" ").toLowerCase();
        return words.every((word) => haystack.includes(word));
      });
      if (!found.length) return words.length ? "No model matches." : "No models are available.";
      const lines = found.slice(0, MODEL_LIST_MAX).map((model) => {
        const name = model.name && model.name !== model.id ? `: ${model.name}` : "";
        const serves = model.resolvesTo ? `, now ${model.resolvesTo.name ?? model.resolvesTo.id}` : "";
        return `${model.id}${name}${serves}${model.id === current ? " (current)" : ""}`;
      });
      if (found.length > MODEL_LIST_MAX) lines.push(`${found.length - MODEL_LIST_MAX} more match; narrow the search.`);
      return lines.join("\n");
    },
  };
}

/** The first line of show_draft's result: the card the transcript draws. */
export const DRAFT_MARKER = "crew-draft ";
/** show_draft: a draft the person edits, copies or moves to the message box, instead of text to copy out of a reply. */
function showDraft(): CrewTool {
  return {
    name: "show_draft",
    description: "Show a draft (an email, a post, a message to someone) as an editable card the person can change, copy or move to their message box. "
      + "Use it when the person will send or paste the text themselves. Nothing is sent.",
    parameters: object({ text: { type: "string", description: "The draft." }, title: { type: "string", description: "A short title, like \"Reply to Dana\"." } }, ["text"]),
    approval: "never",
    run: (args) => {
      const draft = text(args, "text", 20_000)!;
      const title = text(args, "title", HEADLINE_MAX, false) ?? "";
      return `${DRAFT_MARKER}${JSON.stringify({ title, text: draft })}\nShowed the person the draft as an editable card. It is not sent.`;
    },
  };
}

function messagePerson(plan: CrewRunPlan, ctx: CrewFeatureContext): CrewTool {
  return {
    name: "message_person",
    description: "Reach the person in their Inbox (never a bot): news they may miss, or when you are asked to tell them something. "
      + "Their answer comes back here. Only what you write goes; the first line is the headline.",
    parameters: object({ message: { type: "string", description: "What to tell them; the first line is the headline." } }, ["message"]),
    approval: "never",
    run: async (args) => {
      const message = text(args, "message", 8_000)!;
      const headline = cut(message.split("\n").find((line) => line.trim())!.trim(), HEADLINE_MAX);
      const chat = ctx.chatFor(plan.conversationId) ?? plan.chat;
      await ctx.app.postInbox({ kind: "messaged", chat, conversationId: plan.conversationId, botId: plan.speaker.id, headline, text: message });
      return "Sent to the person's Inbox.";
    },
  };
}

// Conversations a swarm started: their runs do not get swarm, so a part cannot start a swarm of its own.
const swarmThreads = new Set<string>();
// Threads a start_thread call waits on (report_back): they do not get start_thread themselves.
const reportingThreads = new Set<string>();

/** Thread tools for bots: rename and choose threads, swarm, list models, and message the person. */
export const threads = defineCrewFeature<ThreadsApi>({
  id: "threads",
  title: "Threads",
  handlers: {
    plans: async (_ctx, conversationId) => plansOf(String(conversationId)),
    decide: async (_ctx, id, decision) => decidePlan(id, decision),
  },
  tools: (plan, ctx) => {
    if (plan.chat.kind !== "bot") return [listModels(plan, ctx), messagePerson(plan, ctx), showDraft()];
    return [
      renameThread(plan, ctx), setMainThread(plan, ctx), listThreads(plan, ctx),
      ...(swarmThreads.has(plan.conversationId) ? [] : [swarm(plan, ctx, swarmThreads)]),
      ...botThreadTools(plan, ctx, reportingThreads),
      listModels(plan, ctx), messagePerson(plan, ctx), showDraft(),
    ];
  },
  onConversationDeleted: (conversationId) => { swarmThreads.delete(conversationId); reportingThreads.delete(conversationId); },
});
