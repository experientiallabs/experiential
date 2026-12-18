import { randomUUID } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { activePath, emptyMeta, newestLeaf } from "../../crew-chat-branches.js";
import type { AttachmentRef, ChatApi, ChatSendOptions, ConversationMeta, ConversationQueue, QueuedMessage, RunLink, SendResult } from "../../crew-chat-types.js";
import type { RunEndStatus } from "../../../../src/runner/protocol.js";
import type { Conversation, CrewChat, SkillRef, Turn } from "../../shared.js";
import type { CrewRosterStore, CrewSendOptions } from "../crew.js";
import { defineCrewFeature, type CrewFeature } from "../crew-features/types.js";
import type { DesktopService } from "../service.js";
import { checkedId, checkedText, writeJson } from "../storage.js";
import { AttachmentStaging, STAGING_BYTES } from "./chat/attachments.js";
import { activityPart, type ActivityDeps } from "./chat/activity.js";
import { cardsPart, type CardDeps } from "./chat/cards.js";
import { gatewayText } from "./chat/gateway-text.js";
import type { ChatPart } from "./chat/parts.js";
import { webPart, type WebDeps } from "./chat/web.js";
import { ConversationMetaStore } from "./chat/meta.js";
import { continueFrom, sessionLeaf } from "./chat/session-file.js";
import { findInTurns, latestContext, runWords, transcriptMarkdown } from "./chat/transcript.js";

/** The parts of the app the chat actions drive. Injected so they can be tested without Electron. */
export interface ChatActionsDeps extends WebDeps, CardDeps, ActivityDeps {
  service: Pick<DesktopService, "steer" | "stop" | "isWorking" | "listen" | "activeState" | "gatewayConnection" | "store" | "changeConversation">;
  crew: Pick<CrewRosterStore, "roster" | "send" | "chatFor">;
  /** `<app data>/crew/chat`. */
  root: string;
  /** Asks where to save a file; null when the user cancels. */
  savePath(defaultName: string): Promise<string | null>;
  /** Asks for files to attach. */
  openPaths(): Promise<string[]>;
}

type Pending = { parent: string | null; base?: string | null; kind?: RunLink["kind"] };
const QUEUE_LIMIT = 50;

/** The chat surface's host actions: steer, queue, branches, find, export and attachments (`ChatApi`). */
export function conversationActions(deps: ChatActionsDeps): CrewFeature {
  const { service, crew } = deps;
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
  const staging = new AttachmentStaging(join(deps.root, "staging"));
  const queuesPath = join(deps.root, "queues.json");
  let queues: Record<string, ConversationQueue> = {};
  let queueWrite: Promise<unknown> = Promise.resolve();
  const pending = new Map<string, Pending>();
  const endings = new Map<string, (() => void)[]>();
  const suggestions = new Map<string, { runId: string; text: string | null }>();
  let emit: (name: string, payload?: unknown) => void = () => {};

  const conversationOf = (chat: CrewChat): string => {
    const roster = crew.roster();
    const record = chat?.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : chat?.kind === "channel" ? roster.channels.find((channel) => channel.id === chat.id) : undefined;
    if (!record) throw new Error("This bot or channel no longer exists.");
    // A channel's thread is its own conversation, kept by the rooms feature.
    if (chat.kind === "channel" && typeof chat.thread === "string" && chat.thread !== record.conversationId) {
      if (crew.chatFor(chat.thread)?.id !== record.id) throw new Error("This thread no longer exists.");
      return chat.thread;
    }
    return record.conversationId;
  };
  const running = (id: string) => service.activeState().some((run) => run.conversationId === id);
  const idle = (id: string) => {
    if (service.isWorking(id)) throw new Error("Wait for the bot to finish, or stop it first.");
  };
  const directory = (id: string) => service.store.directory(id);
  const saveQueues = () => {
    const snapshot = structuredClone(queues);
    queueWrite = queueWrite.catch(() => {}).then(async () => { await mkdir(deps.root, { recursive: true, mode: 0o700 }); await writeJson(queuesPath, snapshot); });
    return queueWrite;
  };
  const queueOf = (id: string): ConversationQueue => queues[id] ?? { items: [], paused: false };
  const setQueue = async (id: string, queue: ConversationQueue) => {
    if (queue.items.length) queues[id] = queue; else delete queues[id];
    await saveQueues();
    emit("queue", { conversationId: id });
    return queueOf(id);
  };
  const history = async (id: string): Promise<{ conversation: Conversation; turns: Turn[]; meta: ConversationMeta; path: string[] }> => {
    const conversation = service.store.get(id);
    const [turns, saved] = await Promise.all([service.store.history(id), metas.read(id)]);
    return { conversation, turns, meta: saved.meta, path: activePath(conversation.runs, saved.meta) };
  };

  /** Starts a run now, recording where it sits among the conversation's branches. */
  async function start(chat: CrewChat, text: string, options: { attachments?: AttachmentRef[]; paths?: string[]; model?: string; skill?: SkillRef; conversationId?: string }, link?: Pending): Promise<SendResult> {
    const id = options.conversationId ?? conversationOf(chat);
    const conversation = service.store.get(id);
    const delivered = options.attachments?.length ? await staging.deliver(options.attachments, await service.store.workingDirectory(id), !conversation.temporary) : [];
    const paths = [...options.paths ?? [], ...delivered];
    if (link) pending.set(id, link);
    const sendOptions: CrewSendOptions = { ...(paths.length ? { attachments: paths } : {}), ...(options.model ? { model: options.model } : {}), ...(options.conversationId ? { conversationId: options.conversationId } : {}) };
    try {
      const result = await crew.send(chat, text, options.skill, sendOptions);
      await Promise.all((options.attachments ?? []).map((ref) => staging.discard(ref.id).catch(() => {})));
      return { delivered: "started", conversationId: result.id, runId: result.runs.at(-1) };
    } catch (error) {
      if (pending.get(id) === link) pending.delete(id);
      throw error;
    }
  }

  async function enqueue(chat: CrewChat, id: string, text: string, options: ChatSendOptions): Promise<SendResult> {
    const queue = queueOf(id);
    if (queue.items.length >= QUEUE_LIMIT) throw new Error(`At most ${QUEUE_LIMIT} messages can wait for one chat.`);
    const item: QueuedMessage = { id: randomUUID(), conversationId: id, chat, text, attachments: options.attachments ?? [], ...(options.model ? { model: options.model } : {}), createdAt: Date.now() };
    await setQueue(id, { items: [...queue.items, item], paused: queue.paused && service.isWorking(id) ? queue.paused : false });
    return { delivered: "queued", conversationId: id, id: item.id };
  }

  async function steerText(id: string, text: string, attachments: AttachmentRef[]): Promise<boolean> {
    const conversation = service.store.get(id);
    const paths = attachments.length ? await staging.deliver(attachments, await service.store.workingDirectory(id), !conversation.temporary) : [];
    const note = paths.length ? `\n\n(Attached files, in the working directory: ${paths.join(", ")})` : "";
    const steered = await service.steer(id, `${text}${note}`);
    if (steered) await Promise.all(attachments.map((ref) => staging.discard(ref.id).catch(() => {})));
    return steered;
  }

  const waitForEnd = (id: string) => new Promise<void>((resolve) => {
    if (!service.isWorking(id)) { resolve(); return; }
    endings.set(id, [...endings.get(id) ?? [], resolve]);
  });

  async function runNext(id: string): Promise<void> {
    const queue = queueOf(id);
    const [next, ...rest] = queue.items;
    if (!next || queue.paused || service.isWorking(id)) return;
    await setQueue(id, { items: rest, paused: false });
    try { await start(next.chat, next.text, { attachments: next.attachments, ...(next.model ? { model: next.model } : {}) }); }
    catch (error) {
      // The message goes back to the front, and the queue waits for the user.
      await setQueue(id, { items: [next, ...queueOf(id).items], paused: true });
      emit("send-failed", { conversationId: id, message: (error as Error).message });
    }
  }

  const ended = async (id: string, runId: string, status: RunEndStatus) => {
    await metas.change(id, async (saved) => {
      (saved.session[runId] ??= {}).leaf = await sessionLeaf(directory(id)).catch(() => null);
    }).catch(() => {});
    emit("meta", { conversationId: id });
    for (const resolve of endings.get(id)?.splice(0) ?? []) resolve();
    if (!queueOf(id).items.length) return;
    if (status === "aborted") { await setQueue(id, { ...queueOf(id), paused: true }); return; }
    await runNext(id);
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
      const options = (optionsValue ?? {}) as ChatSendOptions;
      const attachments = options.attachments ?? [];
      const prompt = typeof promptValue === "string" ? promptValue : "";
      if (!prompt.trim() && !attachments.length && !options.skill) throw new Error("Write a message first.");
      const text = prompt.trim() || (attachments.length ? "See the attached files." : "");
      if (text) checkedText(text, 100_000, "Message");
      const id = options.conversationId ? checkedId(options.conversationId) : conversationOf(chat);
      const mode = options.mode ?? "auto";
      // A working channel takes a plain message into its rounds (the rooms feature queues it there); steer and queue stay explicit.
      if (!service.isWorking(id) || (chat.kind === "channel" && mode === "auto" && !options.conversationId)) return start(chat, text, options);
      if (mode === "restart") {
        await service.stop(id);
        await waitForEnd(id);
        return start(chat, text, options);
      }
      if ((mode === "auto" || mode === "steer") && running(id) && !options.skill && await steerText(id, text, attachments)) return { delivered: "steered", conversationId: id };
      return enqueue(chat, id, text, options);
    },
    queue: async (_ctx, id) => queueOf(checkedId(id)),
    removeQueued: async (_ctx, idValue, itemId) => {
      const id = checkedId(idValue);
      const queue = queueOf(id);
      // Staged files stay for a day, so Undo can put the message back; the sweep removes them.
      return setQueue(id, { ...queue, items: queue.items.filter((entry) => entry.id !== itemId) });
    },
    steerQueued: async (_ctx, idValue, itemId) => {
      const id = checkedId(idValue);
      const queue = queueOf(id);
      const item = queue.items.find((entry) => entry.id === itemId);
      if (!item) throw new Error("This message already left the queue.");
      if (!running(id) || !await steerText(id, item.text, item.attachments)) throw new Error("The bot finished its turn. The message stays in the queue.");
      return setQueue(id, { ...queue, items: queue.items.filter((entry) => entry.id !== itemId) });
    },
    resumeQueue: async (_ctx, idValue) => {
      const id = checkedId(idValue);
      await setQueue(id, { ...queueOf(id), paused: false });
      await runNext(id);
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
    compact: async (_ctx, chatValue) => {
      const chat = chatValue as CrewChat;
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
    },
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
    pickFiles: async () => {
      const paths = await deps.openPaths();
      return Promise.all(paths.slice(0, 20).map((path) => staging.stagePath(path)));
    },
    stageBytes: async (_ctx, name, bytes) => staging.stageBytes(name, bytes),
    stagePaste: async (_ctx, text) => staging.stagePaste(text),
    readStaged: async (_ctx, id) => staging.readText(id as string),
    discardStaged: async (_ctx, id) => staging.discard(id as string),
    attachmentStorage: async () => ({ ...await staging.used(), max: STAGING_BYTES }),
    clearAttachments: async () => { await staging.clear(10 * 60 * 1000); return { ...await staging.used(), max: STAGING_BYTES }; },
  } satisfies Parameters<typeof defineCrewFeature<ChatApi>>[0]["handlers"];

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
      try {
        const saved = JSON.parse(await readFile(queuesPath, "utf8")) as unknown;
        if (saved && typeof saved === "object" && !Array.isArray(saved)) {
          // A queue left by a closed app waits for the user rather than running on its own.
          queues = Object.fromEntries(Object.entries(saved as Record<string, ConversationQueue>).map(([id, queue]) => [id, { ...queue, paused: true }]));
        }
      } catch { /* No queue yet, or a damaged one: nothing waits. */ }
      void staging.sweep().catch(() => {});
      service.listen({
        started: ({ conversationId: id, runId }) => {
          const link = pending.get(id);
          pending.delete(id);
          void metas.change(id, async (saved) => {
            const runs = service.store.get(id).runs.filter((run) => run !== runId);
            const parent = link ? link.parent : (runs.length ? activePath(runs, saved.meta).at(-1) ?? null : null);
            const next = saved.meta.next;
            saved.meta.links[runId] = { parent, ...(next?.fresh || next?.summary ? { fresh: true } : {}), ...(link?.kind ? { kind: link.kind } : {}) };
            saved.session[runId] = { base: link?.base !== undefined ? link.base : next ? next.base ?? null : parent ? saved.session[parent]?.leaf ?? null : null };
            if (next?.summary) saved.meta.summaries[runId] = next.summary;
            saved.meta.next = null;
            saved.meta.active = runId;
          }).then(() => emit("meta", { conversationId: id }), () => {});
        },
        ended: ({ conversationId, runId, status }) => { void ended(conversationId, runId, status); },
        deleted: (id) => {
          metas.forget(id);
          if (queues[id]) { delete queues[id]; void saveQueues(); }
        },
      });
    },
  };
}

/** The reactions a message can carry. Stored as the reaction's name, drawn as an icon. */
export const REACTIONS = new Set(["yes", "no", "love", "funny", "celebrate", "looking"]);
