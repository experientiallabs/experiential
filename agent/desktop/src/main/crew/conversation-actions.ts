import { randomUUID } from "node:crypto";
import { rm, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { activePath, emptyMeta, newestLeaf } from "../../crew-chat-branches.js";
import type { AttachmentRef, ChatApi, ChatSendOptions, ConversationMeta, RunLink, SendMode, SendResult } from "../../crew-chat-types.js";
import { conversationQueue } from "../../crew-chat-queue.js";
import type { Conversation, CrewChat, CrewQueueItem, CrewSendMode, SkillRef, Turn } from "../../shared.js";
import type { CrewRosterStore, CrewSendOptions, CrewSendOutcome } from "../crew.js";
import { defineCrewFeature, type CrewFeature, type CrewFeatureContext } from "../crew-features/types.js";
import type { DesktopService } from "../service.js";
import { checkedId, checkedText } from "../storage.js";
import { AttachmentStaging, deliveredFiles, STAGING_BYTES } from "./chat/attachments.js";
import { activityPart, type ActivityDeps } from "./chat/activity.js";
import { cardsPart, type CardDeps } from "./chat/cards.js";
import { gatewayText } from "./chat/gateway-text.js";
import type { ChatPart } from "./chat/parts.js";
import { webPart, type WebDeps } from "./chat/web.js";
import { ConversationMetaStore } from "./chat/meta.js";
import { continueFrom, sessionLeaf, toolResultText } from "./chat/session-file.js";
import { findInTurns, latestContext, runWords, transcriptMarkdown } from "./chat/transcript.js";
import { migrateChatQueues } from "./chat/queue-migration.js";
import type { CrewRuns } from "./scheduler.js";

/** The parts of the app the chat actions drive. Injected so they can be tested without Electron. */
export interface ChatActionsDeps extends WebDeps, CardDeps, ActivityDeps {
  service: Pick<DesktopService, "stop" | "isWorking" | "listen" | "gatewayConnection" | "store" | "changeConversation">;
  crew: Pick<CrewRosterStore, "roster" | "send" | "chatFor">;
  /** The run scheduler: its one queue holds the chat's waiting messages. */
  runs: Pick<CrewRuns, "list" | "cancel" | "steer" | "resume" | "adopt" | "takeParts">;
  /** The staged attachments, shared with the scheduler, which delivers a waiting message's files when it starts. */
  staging?: AttachmentStaging;
  /** `<app data>/crew/chat`. */
  root: string;
  /** Asks where to save a file; null when the user cancels. */
  savePath(defaultName: string): Promise<string | null>;
  /** Asks for files to attach. */
  openPaths(): Promise<string[]>;
  /** Receives the chat's compaction, so keep-warm's warm summary (RJ-014) uses it instead of a summarizer of its own. */
  exposeCompact?(compact: (conversationId: string) => Promise<void>): void;
}

type Pending = { parent: string | null; base?: string | null; kind?: RunLink["kind"] };
/** How a chat send asks the scheduler to treat a working conversation: Enter (auto) goes into the running turn when it can. */
/** How many removed queue messages, and for how long, Undo can put back. */
const REMOVED_KEPT = 50;
const REMOVED_MS = 10 * 60_000;
const SCHEDULER_MODE: Record<SendMode, CrewSendMode> = { auto: "steer", steer: "steer", queue: "queue", restart: "restart" };

/** The chat surface's host actions: steer, queue, branches, find, export and attachments (`ChatApi`). Its queue is the run scheduler's. */
export function conversationActions(deps: ChatActionsDeps): CrewFeature {
  const { service, crew, runs } = deps;
  const store = new ConversationMetaStore(join(deps.root, "conversations"));
  // Every change tells the renderer, so a branch switch or a pin shows at once.
  const metas = {
    read: (id: string) => store.read(id),
    forget: (id: string) => store.forget(id),
    change: async <T>(id: string, action: Parameters<typeof store.change<T>>[1]): Promise<T> => {
      const value = await store.change(id, action);
      emit("meta", { conversationId: id });
      return value;
    },
  };
  const staging = deps.staging ?? new AttachmentStaging(join(deps.root, "staging"));
  const pending = new Map<string, Pending>();
  const endings = new Map<string, (() => void)[]>();
  const suggestions = new Map<string, { runId: string; text: string | null }>();
  let emit: (name: string, payload?: unknown) => void = () => {};

  const conversationOf = (chat: CrewChat): string => {
    const roster = crew.roster();
    const record = chat?.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : chat?.kind === "channel" ? roster.channels.find((channel) => channel.id === chat.id) : undefined;
    if (!record) throw new Error("This bot or channel no longer exists.");
    // A bot's thread, or a channel's thread kept by the rooms feature, is its own conversation.
    if (typeof chat.thread === "string" && chat.thread !== record.conversationId) {
      if (crew.chatFor(chat.thread)?.id !== record.id) throw new Error("This thread no longer exists.");
      return chat.thread;
    }
    return record.conversationId;
  };
  /** Summarizes a chat so its next message starts from the summary (the Compact action, and keep-warm's warm summary). */
  const compact = async (chat: CrewChat) => {
    const id = conversationOf(chat);
    idle(id);
    const { turns, path } = await history(id);
    const shown = new Set(path);
    const words = turns.filter((turn) => shown.has(turn.id)).map(runWords);
    const transcript = words.map((entry) => `User: ${entry.user}\n\nAssistant: ${entry.bot}`).join("\n\n---\n\n");
    if (!transcript.trim()) throw new Error("Nothing to compact yet.");
    const roster = crew.roster();
    const model = chat.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id)?.model
      : roster.bots.find((bot) => bot.id === roster.channels.find((channel) => channel.id === chat.id)?.leadId)?.model;
    const gateway = await service.gatewayConnection();
    const summary = await gatewayText(gateway, model ?? "experiential-large", [
      { role: "system", content: "Summarize this conversation so the assistant can continue it. Keep decisions, facts, names, file paths, open tasks and the user's preferences. Write plain prose and short lists, under 400 words." },
      { role: "user", content: transcript.slice(-200_000) },
    ]);
    if (!summary) throw new Error("The model returned an empty summary. Try again.");
    return metas.change(id, async (saved) => {
      saved.meta.next = { summary, base: await continueFrom(directory(id), null, summary) };
      return saved.meta;
    });
  };
  deps.exposeCompact?.(async (conversationId) => {
    const chat = crew.chatFor(conversationId);
    if (chat) await compact(chat);
  });

  const idle = (id: string) => {
    if (service.isWorking(id)) throw new Error("Wait for the bot to finish, or stop it first.");
  };
  const directory = (id: string) => service.store.directory(id);
  const queueOf = (id: string) => conversationQueue(runs.list(), id);
  /** Messages removed from a queue, kept whole (skill, files, model, effort) for their Undo. */
  const removed = new Map<string, { item: CrewQueueItem; at: number }>();
  const history = async (id: string): Promise<{ conversation: Conversation; turns: Turn[]; meta: ConversationMeta; path: string[] }> => {
    const conversation = service.store.get(id);
    const [turns, saved] = await Promise.all([service.store.history(id), metas.read(id)]);
    return { conversation, turns, meta: saved.meta, path: activePath(conversation.runs, saved.meta) };
  };

  /**
   * Sends a message through the roster and its run scheduler: it starts now, goes into the running
   * turn, or waits in the scheduler's queue with its staged files (delivered when it starts). `link`
   * records where the run sits among the conversation's branches.
   */
  async function start(chat: CrewChat, text: string, options: { attachments?: AttachmentRef[]; paths?: string[]; model?: string; effort?: string; skill?: SkillRef; conversationId?: string; mode?: SendMode; sendId?: string }, link?: Pending): Promise<SendResult> {
    const id = options.conversationId ?? conversationOf(chat);
    if (link) pending.set(id, link);
    const heard: { outcome: CrewSendOutcome } = { outcome: { delivered: "started" } };
    const sendOptions: CrewSendOptions = {
      // In a channel the send key waits for the round; only an explicit Steer goes into a member's turn.
      mode: chat.kind === "channel" && (options.mode ?? "auto") === "auto" ? "queue" : SCHEDULER_MODE[options.mode ?? "auto"],
      ...(options.sendId ? { sendId: options.sendId } : {}),
      ...(options.paths?.length ? { attachments: options.paths } : {}), ...(options.attachments?.length ? { staged: options.attachments } : {}),
      ...(options.model ? { model: options.model } : {}), ...(options.effort ? { effort: options.effort } : {}), ...(options.conversationId ? { conversationId: options.conversationId } : {}),
      outcome: (result) => { heard.outcome = result; },
    };
    try {
      const result = await crew.send(chat, text, options.skill, sendOptions);
      const { outcome } = heard;
      // A message that did not start now leaves its branch link for the run that does.
      if (outcome.delivered !== "started" && pending.get(id) === link) pending.delete(id);
      switch (outcome.delivered) {
        case "steered": return { delivered: "steered", conversationId: id };
        case "queued": return { delivered: "queued", conversationId: id, id: outcome.id };
        case "started": return { delivered: "started", conversationId: result.id, runId: result.runs.at(-1) };
      }
    } catch (error) {
      if (pending.get(id) === link) pending.delete(id);
      throw error;
    }
  }

  const waitForEnd = (id: string) => new Promise<void>((resolve) => {
    if (!service.isWorking(id)) { resolve(); return; }
    endings.set(id, [...endings.get(id) ?? [], resolve]);
  });

  const ended = async (id: string, runId: string) => {
    await metas.change(id, async (saved) => {
      (saved.session[runId] ??= {}).leaf = await sessionLeaf(directory(id)).catch(() => null);
    }).catch(() => {});
    emit("meta", { conversationId: id });
    for (const resolve of endings.get(id)?.splice(0) ?? []) resolve();
  };

  const branchable = async (id: string, runId: string): Promise<{ base: string | null; parent: string | null }> => {
    const { conversation, meta } = await history(id);
    if (!conversation.runs.includes(runId)) throw new Error("This message is no longer in the conversation.");
    const saved = await metas.read(id);
    const parent = meta.links[runId]?.parent ?? conversation.runs[conversation.runs.indexOf(runId) - 1] ?? null;
    const recorded = saved.session[runId]?.base;
    const base = recorded !== undefined ? recorded : parent === null ? null : saved.session[parent]?.leaf;
    if (base === undefined) throw new Error("This message was sent before editing was available. Send it again instead.");
    return { base, parent };
  };

  const handlers = {
    send: async (_ctx, chatValue, promptValue, optionsValue) => {
      const chat = chatValue as CrewChat;
      const options = (optionsValue ?? {}) as ChatSendOptions & { sendId?: string };
      const attachments = options.attachments ?? [];
      const prompt = typeof promptValue === "string" ? promptValue : "";
      if (!prompt.trim() && !attachments.length && !options.skill) throw new Error("Write a message first.");
      const text = prompt.trim() || (attachments.length ? "See the attached files." : "");
      if (text) checkedText(text, 100_000, "Message");
      if (options.conversationId) checkedId(options.conversationId);
      // One path for every message: the roster (a working channel's rounds take a plain message) and its run scheduler.
      return start(chat, text, options);
    },
    queue: async (_ctx, id) => queueOf(checkedId(id)),
    // "Load full result": the whole text of a tool result whose event kept only the tail.
    toolResult: async (_ctx, idValue, callId) => {
      if (typeof callId !== "string" || !/^[\w.:-]{1,200}$/.test(callId)) throw new Error("That tool call is not known.");
      return toolResultText(directory(checkedId(idValue)), callId);
    },
    removeQueued: async (_ctx, idValue, itemId) => {
      const id = checkedId(idValue);
      // Staged files stay for a day, so Undo can put the message back; the sweep removes them.
      const item = runs.list().find((entry) => entry.id === itemId && entry.conversationId === id);
      if (item) {
        await runs.cancel(item.id);
        removed.set(item.id, { item, at: Date.now() });
        for (const [key, kept] of removed) if (removed.size > REMOVED_KEPT || Date.now() - kept.at > REMOVED_MS) removed.delete(key);
      }
      return queueOf(id);
    },
    restoreQueued: async (_ctx, idValue, itemId) => {
      const id = checkedId(idValue);
      const kept = typeof itemId === "string" ? removed.get(itemId) : undefined;
      if (!kept || kept.item.conversationId !== id || Date.now() - kept.at > REMOVED_MS) throw new Error("This message can no longer be put back.");
      removed.delete(kept.item.id);
      const { item } = kept;
      // Sent again whole, as a new queued message: an idle bot answers it now, a busy one after its turn.
      await start(item.chat, item.prompt, { mode: "queue", ...(item.staged?.length ? { attachments: item.staged } : {}), ...(item.attachments?.length ? { paths: item.attachments } : {}),
        ...(item.model ? { model: item.model } : {}), ...(item.effort ? { effort: item.effort } : {}), ...(item.skill ? { skill: item.skill } : {}),
        ...(item.fork ? { conversationId: item.conversationId } : {}) });
      return queueOf(id);
    },
    steerQueued: async (_ctx, idValue, itemId) => {
      const id = checkedId(idValue);
      if (!runs.list().some((item) => item.id === itemId && item.conversationId === id)) throw new Error("This message already left the queue.");
      await runs.steer(itemId as string);
      return queueOf(id);
    },
    resumeQueue: async (_ctx, idValue) => {
      const id = checkedId(idValue);
      runs.resume(id);
      return queueOf(id);
    },
    meta: async (_ctx, id) => (await metas.read(checkedId(id))).meta,
    edit: async (_ctx, chatValue, runValue, textValue) => {
      const chat = chatValue as CrewChat;
      const text = checkedText(textValue, 100_000, "Message");
      const id = conversationOf(chat);
      idle(id);
      const runId = checkedId(runValue);
      const { base, parent } = await branchable(id, runId);
      await continueFrom(directory(id), base);
      const original = runWords((await service.store.history(id)).find((turn) => turn.id === runId) ?? { id: runId, index: 0, events: [] });
      return start(chat, text, { paths: original.attachments }, { parent, base, kind: "edit" });
    },
    regenerate: async (_ctx, chatValue, runValue) => {
      const chat = chatValue as CrewChat;
      const id = conversationOf(chat);
      idle(id);
      const runId = checkedId(runValue);
      const turn = (await service.store.history(id)).find((entry) => entry.id === runId);
      const start_ = turn?.events.find((event) => event.type === "run_start");
      if (start_?.type !== "run_start" || !start_.prompt.trim()) throw new Error("This message can't be answered again.");
      const { base, parent } = await branchable(id, runId);
      await continueFrom(directory(id), base);
      return start(chat, start_.prompt, { paths: start_.attachments }, { parent, base, kind: "regenerate" });
    },
    switchBranch: async (_ctx, idValue, runValue) => {
      const id = checkedId(idValue);
      idle(id);
      const runId = checkedId(runValue);
      return metas.change(id, async (saved) => {
        const runs = service.store.get(id).runs;
        if (!runs.includes(runId)) throw new Error("This version is no longer in the conversation.");
        const leafRun = newestLeaf(runs, saved.meta, runId);
        const leaf = saved.session[leafRun]?.leaf;
        if (leaf === undefined) throw new Error("This version can't be continued. Edit the message instead.");
        await continueFrom(directory(id), leaf);
        saved.meta.active = leafRun;
        saved.meta.next = null;
        return saved.meta;
      });
    },
    startFresh: async (_ctx, idValue) => {
      const id = checkedId(idValue);
      idle(id);
      return metas.change(id, async (saved) => {
        saved.meta.next = { fresh: true, base: await continueFrom(directory(id), null) };
        return saved.meta;
      });
    },
    compact: async (_ctx, chatValue) => compact(chatValue as CrewChat),

    pin: async (_ctx, idValue, target) => {
      const id = checkedId(idValue);
      const value = target as { runId?: unknown; side?: unknown } | null;
      return metas.change(id, (saved) => {
        saved.meta.pinned = value === null ? null : { runId: checkedId(value?.runId), side: value?.side === "user" ? "user" : "bot" };
        return saved.meta;
      });
    },
    react: async (_ctx, idValue, key, reaction) => {
      const id = checkedId(idValue);
      if (typeof key !== "string" || !/^[a-f0-9-]{36}:(user|bot)$/.test(key)) throw new Error("Unknown message.");
      if (typeof reaction !== "string" || !REACTIONS.has(reaction)) throw new Error("Unknown reaction.");
      return metas.change(id, (saved) => {
        const current = saved.meta.reactions[key] ?? [];
        const next = current.includes(reaction) ? current.filter((entry) => entry !== reaction) : [...current, reaction];
        if (next.length) saved.meta.reactions[key] = next; else delete saved.meta.reactions[key];
        return saved.meta;
      });
    },
    seen: async (_ctx, idValue, runValue) => {
      const id = checkedId(idValue);
      const runId = runValue === null ? null : checkedId(runValue);
      await metas.change(id, (saved) => { saved.meta.lastSeen = runId; });
    },
    keepFork: async (_ctx, chatValue, runValue, forkValue, titleValue) => {
      const id = conversationOf(chatValue as CrewChat);
      const runId = checkedId(runValue);
      const forkId = checkedId(forkValue);
      if (service.store.get(forkId).forkedFrom?.id !== id) throw new Error("This conversation is not a fork of this chat.");
      const title = typeof titleValue === "string" && titleValue.trim() ? titleValue.trim().slice(0, 80) : "Fork";
      return metas.change(id, (record) => {
        const key = `${runId}:bot`;
        const forks = (record.meta.forks[key] ?? []).filter((fork) => fork.conversationId !== forkId);
        record.meta.forks[key] = [...forks, { conversationId: forkId, title }];
        return record.meta;
      });
    },
    discardFork: async (_ctx, chatValue, forkValue) => {
      const id = conversationOf(chatValue as CrewChat);
      const forkId = checkedId(forkValue);
      if (service.store.get(forkId).forkedFrom?.id !== id) throw new Error("This conversation is not a fork of this chat.");
      if (service.isWorking(forkId)) await service.stop(forkId);
      await waitForEnd(forkId);
      await service.changeConversation(forkId, "delete");
      await metas.change(id, (record) => {
        for (const [key, forks] of Object.entries(record.meta.forks)) {
          const rest = forks.filter((fork) => fork.conversationId !== forkId);
          if (rest.length) record.meta.forks[key] = rest; else delete record.meta.forks[key];
        }
      });
    },
    fork: async (_ctx, chatValue, runValue, optionsValue) => {
      const chat = chatValue as CrewChat;
      const id = conversationOf(chat);
      const runId = checkedId(runValue);
      idle(id);
      const saved = await metas.read(id);
      const leaf = saved.session[runId]?.leaf;
      if (leaf === undefined) throw new Error("This reply was written before forking was available.");
      const fork = await service.changeConversation(id, "fork");
      const source = service.store.get(id);
      const words = runWords((await service.store.history(id)).find((turn) => turn.id === runId) ?? { id: runId, index: 0, events: [] });
      const title = (words.user || source.title).replace(/\s+/g, " ").slice(0, 60);
      await continueFrom(directory(fork.id), leaf);
      // The fork shows the branch up to this reply and continues from there.
      await metas.change(fork.id, (forkMeta) => {
        forkMeta.meta = { ...emptyMeta(), links: saved.meta.links, active: runId };
        forkMeta.session = structuredClone(saved.session);
      });
      if ((optionsValue as { side?: unknown } | undefined)?.side !== true) await metas.change(id, (record) => {
        const key = `${runId}:bot`;
        record.meta.forks[key] = [...record.meta.forks[key] ?? [], { conversationId: fork.id, title }];
      });
      emit("meta", { conversationId: id });
      return { conversationId: fork.id, title };
    },
    find: async (_ctx, idValue, query) => {
      const id = checkedId(idValue);
      if (typeof query !== "string" || query.length > 500) throw new Error("Search for at most 500 characters.");
      const { turns, path } = await history(id);
      return findInTurns(turns, query, new Set(path));
    },
    markdown: async (_ctx, idValue, runValue) => markdownOf(checkedId(idValue), runValue === undefined ? undefined : checkedId(runValue)),
    saveMarkdown: async (_ctx, idValue, runValue) => {
      const id = checkedId(idValue);
      const text = await markdownOf(id, runValue === undefined ? undefined : checkedId(runValue));
      const title = service.store.get(id).title.replace(/[^\p{L}\p{N} _-]+/gu, "").trim().slice(0, 60) || "conversation";
      const path = await deps.savePath(`${title}${runValue === undefined ? "" : " reply"}.md`);
      if (!path) return false;
      await writeFile(path, text, { mode: 0o600 });
      return true;
    },
    context: async (_ctx, idValue) => {
      const id = checkedId(idValue);
      const { turns, path } = await history(id);
      const shown = new Set(path);
      return { ...latestContext(turns.filter((turn) => shown.has(turn.id))), window: null };
    },
    suggest: async (_ctx, chatValue) => {
      const chat = chatValue as CrewChat;
      const id = conversationOf(chat);
      if (service.isWorking(id)) return null;
      const { turns, path } = await history(id);
      const last = turns.find((turn) => turn.id === path.at(-1));
      if (!last) return null;
      const cached = suggestions.get(id);
      if (cached?.runId === last.id) return cached.text;
      const words = runWords(last);
      if (!words.bot) return null;
      const gateway = await service.gatewayConnection();
      const roster = crew.roster();
      const model = (chat.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : roster.bots.find((bot) => bot.id === roster.channels.find((channel) => channel.id === chat.id)?.leadId))?.model;
      const text = (await gatewayText(gateway, model ?? "experiential-small", [
        { role: "system", content: "Suggest the single most likely next message the user will send, under 15 words, in their voice. Reply with the message only, no quotes. If nothing fits, reply with nothing." },
        { role: "user", content: `User: ${words.user.slice(-4000)}\n\nAssistant: ${words.bot.slice(-8000)}` },
      ], AbortSignal.timeout(20_000))).replace(/^["']|["']$/g, "").split("\n")[0]!.trim().slice(0, 200) || null;
      suggestions.set(id, { runId: last.id, text });
      return text;
    },
    pickFiles: async () => staging.stagePaths(await deps.openPaths()),
    stageBytes: async (_ctx, name, bytes) => staging.stageBytes(name, bytes),
    stagePaste: async (_ctx, text) => staging.stagePaste(text),
    readStaged: async (_ctx, id) => staging.readText(id as string),
    discardStaged: async (_ctx, id) => staging.discard(id as string),
    attachmentStorage: async (ctx) => attachmentUse(ctx),
    clearAttachments: async (ctx) => {
      // Staged files of a draft written in the last ten minutes stay; every delivered copy goes.
      const before = await staging.used();
      await staging.clear(10 * 60 * 1000);
      const after = await staging.used();
      const delivered = await deliveredFiles(await conversationFolders(ctx));
      let removed = before.files - after.files, freed = before.bytes - after.bytes;
      for (const file of delivered) if (await rm(file.path, { force: true }).then(() => true, () => false)) { removed += 1; freed += file.bytes; }
      return { ...await attachmentUse(ctx), removed, freed };
    },
  } satisfies Parameters<typeof defineCrewFeature<ChatApi>>[0]["handlers"];

  /** Every conversation folder of the crew: each bot's chat and threads, and each channel's. */
  async function conversationFolders(ctx: CrewFeatureContext): Promise<string[]> {
    const roster = crew.roster();
    const ids = [...roster.bots.flatMap((bot) => [bot.conversationId, ...bot.threads]), ...roster.channels.map((channel) => channel.conversationId)];
    return (await Promise.all([...new Set(ids)].map((id) => ctx.workingDirectory(id).catch(() => null)))).filter((dir): dir is string => !!dir);
  }
  async function attachmentUse(ctx: CrewFeatureContext): Promise<{ bytes: number; files: number; max: number; deliveredBytes: number; deliveredFiles: number }> {
    const delivered = await deliveredFiles(await conversationFolders(ctx));
    return { ...await staging.used(), max: STAGING_BYTES, deliveredBytes: delivered.reduce((sum, file) => sum + file.bytes, 0), deliveredFiles: delivered.length };
  }

  async function markdownOf(id: string, runId?: string): Promise<string> {
    const { conversation, turns, path } = await history(id);
    const shown = new Set(runId ? [runId] : path);
    const roster = crew.roster();
    const chat = crew.chatFor(id) ?? crew.chatFor(conversation.forkedFrom?.id ?? "");
    const bot = chat?.kind === "bot" ? roster.bots.find((entry) => entry.id === chat.id) : undefined;
    const channel = chat?.kind === "channel" ? roster.channels.find((entry) => entry.id === chat.id) : undefined;
    const lead = roster.bots.find((entry) => entry.id === channel?.leadId);
    const selected = turns.filter((turn) => shown.has(turn.id));
    if (runId) return runWords(selected[0] ?? { id: runId, index: 0, events: [] }).bot ? `${runWords(selected[0]!).bot}\n` : "";
    return transcriptMarkdown(bot?.name ?? channel?.name ?? conversation.title, selected, () => bot?.name ?? lead?.name ?? "Bot");
  }

  const parts: ChatPart[] = [webPart(deps), cardsPart(deps), activityPart({ ...deps, root: join(deps.root, "activity"), listen: (listener) => service.listen(listener), isWorking: (id) => service.isWorking(id) })];
  const all = { ...handlers } as Record<string, unknown>;
  for (const part of parts) {
    for (const [name, handler] of Object.entries(part.handlers)) {
      if (name in all) throw new Error(`Two chat actions are named "${name}".`);
      all[name] = handler;
    }
  }
  return {
    id: "chat",
    title: "Chat",
    handlers: all as CrewFeature["handlers"],
    tools: (plan, ctx) => parts.flatMap((part) => part.tools?.(plan, ctx) ?? []),
    instructions: (plan, ctx) => parts.map((part) => part.instructions?.(plan, ctx)).filter(Boolean).join("\n\n") || undefined,
    async onReady(ctx) {
      emit = ctx.emit;
      await Promise.all(parts.map((part) => part.onReady?.(ctx)));
      // An older version kept its own queue (queues.json): its messages join the scheduler's queue once.
      // A failure keeps the file, so the next start tries again.
      await migrateChatQueues(join(deps.root, "queues.json"), crew, runs).catch(() => {});
      void staging.sweep().catch(() => {});
      service.listen({
        started: ({ conversationId: id, runId }) => {
          const link = pending.get(id);
          pending.delete(id);
          const parts = runs.takeParts(id);
          void metas.change(id, async (saved) => {
            const runs = service.store.get(id).runs.filter((run) => run !== runId);
            const parent = link ? link.parent : (runs.length ? activePath(runs, saved.meta).at(-1) ?? null : null);
            const next = saved.meta.next;
            saved.meta.links[runId] = { parent, ...(next?.fresh || next?.summary ? { fresh: true } : {}), ...(link?.kind ? { kind: link.kind } : {}), ...(parts ? { parts } : {}) };
            saved.session[runId] = { base: link?.base !== undefined ? link.base : next ? next.base ?? null : parent ? saved.session[parent]?.leaf ?? null : null };
            if (next?.summary) saved.meta.summaries[runId] = next.summary;
            saved.meta.next = null;
            saved.meta.active = runId;
          }).then(() => emit("meta", { conversationId: id }), () => {});
        },
        ended: ({ conversationId, runId }) => { void ended(conversationId, runId); },
        deleted: (id) => { metas.forget(id); },
      });
    },
  };
}

/** The reactions a message can carry. Stored as the reaction's name, drawn as an icon. */
export const REACTIONS = new Set(["yes", "no", "love", "funny", "celebrate", "looking"]);
