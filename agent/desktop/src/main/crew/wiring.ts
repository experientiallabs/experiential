import { access } from "node:fs/promises";
import type { CrewBot, CrewChat, CrewHold, DesktopEvent, DesktopModel } from "../../shared.js";
import type { RunEndStatus } from "../../../../src/runner/protocol.js";
import type { CrewRosterStore } from "../crew.js";
import { botInstructions, everyBotRules } from "../crew-prompts.js";
import type { CrewRosterServices } from "../crew-features/services.js";
import type { DesktopService } from "../service.js";
import { checkedId, writeJson } from "../storage.js";
import { CrewCheckWork, finalAnswer, turnPrompt } from "./check-work.js";
import { CrewFolders } from "./folders.js";
import { CrewHolds } from "./holds.js";
import { CrewInbox } from "./inbox.js";
import { CrewKeepWarm } from "./keep-warm.js";
import { CrewPlacesStore } from "./places.js";
import type { CrewRuns } from "./scheduler.js";
import { setAvailability } from "../crew-features/rooms.js";
import { CrewSearch } from "./search.js";
import { CrewSoulStore, promptSections } from "./soul.js";
import { CrewWatchdog } from "./watchdog.js";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

/** What the Crew services need from the Electron main process. */
export interface CrewWiringDeps {
  root: string;
  crew: CrewRosterStore;
  runs: CrewRuns;
  service: DesktopService;
  emit(event: DesktopEvent): void;
  handle<Args extends unknown[]>(channel: string, action: (...args: Args) => unknown): void;
  confirm(message: string, detail: string, action: string): Promise<boolean>;
  reveal(path: string): void;
  chooseFolder(): Promise<string | null>;
  /** The signed-in gateway, for short completions (naming threads). */
  gateway(): Promise<{ baseUrl: string; apiKey: string }>;
  models(): Promise<DesktopModel[]>;
  /** RJ-014: the chat's own compaction (P1), for the warm summary of a long idle chat. */
  compact?(conversationId: string): Promise<void>;
}

/**
 * Crew's services around the roster and the run scheduler: search, inbox, places, holds, thread
 * folders, SOUL.md and history, check before done, cache warming and the turn watchdog. Registers
 * their IPC handlers and returns the services features reach as `ctx.app`.
 */
export async function startCrewServices(deps: CrewWiringDeps): Promise<CrewRosterServices> {
  const { root, crew, runs, service, emit, handle } = deps;
  const bot = (id: string): CrewBot | undefined => crew.roster().bots.find((entry) => entry.id === id);

  // A bot at its thread limit is "busy" for a channel's rounds; their turns count toward the limit (crew.runTurn).
  setAvailability((botId) => runs.atLimit(botId));
  const holds = new CrewHolds(root, (channelId) => emit({ type: "crew-holds", channelId }));
  await holds.load();
  crew.holding = holds;
  const soul = new CrewSoulStore(root, { reveal: deps.reveal });
  crew.soul = soul;
  const search = new CrewSearch({ conversations: () => service.store.savedConversations, history: (id) => service.store.history(id), chatFor: (id) => crew.chatFor(id) });
  void search.build();
  const inbox = new CrewInbox(root, { chatFor: (id) => crew.chatFor(id), speakerOf: (conversationId, runId) => crew.speakerOf(conversationId, runId), changed: (items) => emit({ type: "crew-inbox", items }) });
  await inbox.load();
  const places = new CrewPlacesStore(root, { chooseFolder: deps.chooseFolder, exists: (path) => access(path).then(() => true, () => false), changed: (list) => emit({ type: "crew-places", places: list }) });
  await places.load();
  const folders = new CrewFolders({
    roster: crew, title: (id) => service.store.get(id).title, isWorking: (id) => service.isWorking(id), confirm: deps.confirm,
    rename: async (id, title) => { const conversation = service.store.get(id); conversation.title = title; await service.store.save(); emit({ type: "crew-roster" }); },
    excerpt: async (id) => { const turn = (await service.store.history(id))[0]; return turn ? `${turnPrompt(turn)}\n\n${finalAnswer(turn)}` : ""; },
    complete: async (model, prompt) => {
      const gateway = await deps.gateway();
      const response = await fetch(`${gateway.baseUrl}/chat/completions`, { method: "POST", headers: { "content-type": "application/json", authorization: `Bearer ${gateway.apiKey}` },
        body: JSON.stringify({ model, messages: [{ role: "user", content: prompt }], max_tokens: 24, stream: false }), signal: AbortSignal.timeout(30_000) });
      if (!response.ok) throw new Error(`The gateway could not name the thread (${response.status}).`);
      const body = await response.json() as { choices?: { message?: { content?: unknown } }[] };
      const text = body.choices?.[0]?.message?.content;
      return typeof text === "string" ? text : "";
    },
  });

  // Waiters for the next end of a conversation's run (bot tools, check before done).
  const waiters = new Map<string, ((status: RunEndStatus) => void)[]>();
  const waitForEnd = (conversationId: string, signal?: AbortSignal) => new Promise<RunEndStatus>((resolve, reject) => {
    const list = waiters.get(conversationId) ?? [];
    const done = (status: RunEndStatus) => { signal?.removeEventListener("abort", abort); resolve(status); };
    const abort = () => { waiters.set(conversationId, (waiters.get(conversationId) ?? []).filter((entry) => entry !== done)); reject(new Error("Stopped.")); };
    signal?.addEventListener("abort", abort, { once: true });
    waiters.set(conversationId, [...list, done]);
  });
  const lastAnswer = async (conversationId: string) => finalAnswer((await service.store.history(conversationId)).at(-1));

  // Check before done: each bot checks in one conversation of its own, one check at a time.
  const checkThreads: Record<string, string> = await readFile(join(root, "checks.json"), "utf8").then((text) => JSON.parse(text) as Record<string, string>, () => ({}));
  const checking = new Map<string, Promise<unknown>>();
  const checkWork = new CrewCheckWork({
    bot, chatFor: (id) => crew.chatFor(id), history: (id) => service.store.history(id),
    check: (subject, model, instructions, prompt) => {
      const run = (checking.get(subject.id) ?? Promise.resolve()).then(async () => {
        let id = checkThreads[subject.id];
        if (!id || !service.store.conversations.some((entry) => entry.id === id)) {
          const conversation = await service.store.newConversation();
          conversation.title = `${subject.name}: checks`;
          await service.store.save();
          id = checkThreads[subject.id] = conversation.id;
          await writeJson(join(root, "checks.json"), checkThreads);
        }
        const ended = waitForEnd(id);
        await service.send(id, prompt, model, undefined, { instructions });
        await ended;
        return lastAnswer(id);
      });
      checking.set(subject.id, run.catch(() => {}));
      return run;
    },
    fix: async (chat, prompt) => { await crew.send(chat, prompt); },
    failed: (chat, conversationId, subject, issues) => {
      inbox.post({ kind: "failed", chat, conversationId, botId: subject.id, headline: `${subject.name}'s answer did not pass its check`, text: issues });
    },
  });

  const watchdog = new CrewWatchdog({
    limitMinutes: (id) => { const settings = crew.settings(); return settings.turnLimits[id] ?? (crew.chatFor(id)?.kind === "channel" ? settings.groupTurnMinutes : settings.stallMinutes); },
    waitingForUser: (id) => service.approvals.current(id) !== null,
    stop: (id, minutes) => service.stop(id, { stalled: minutes }),
    stopped: (id, minutes) => {
      const chat = crew.chatFor(id);
      const speaker = chat && (chat.kind === "bot" ? bot(chat.id) : undefined);
      const message = `${speaker?.name ?? "The"}${speaker ? "'s" : ""} turn made no progress for ${minutes} minutes and was stopped.`;
      emit({ type: "error", message });
      if (chat) inbox.post({ kind: "failed", chat, conversationId: id, botId: speaker?.id ?? chat.id, headline: message, text: "" });
    },
  });
  watchdog.start();
  const keepWarm = new CrewKeepWarm({
    keepsWarm: (id) => crew.keepsWarm(id), isWorking: (id) => service.isWorking(id), warm: (id) => crew.warm(id),
    contextWindow: (id) => { const chat = crew.chatFor(id); const model = chat?.kind === "bot" ? bot(chat.id)?.model : undefined; return service.knownModels().find((entry) => entry.id === model)?.contextWindow; },
    ...(deps.compact ? { summarize: deps.compact } : {}),
  });
  keepWarm.start();

  service.listen({
    started: (run) => { inbox.started(run.conversationId); watchdog.started(run.conversationId); void folders.activity(run.conversationId).catch(() => {}); },
    events: (run, events) => { watchdog.events(run.conversationId, events); inbox.events(run.conversationId, run.runId, events); keepWarm.events(run.conversationId, events); },
    ended: (run) => {
      watchdog.ended(run.conversationId);
      void search.refresh(run.conversationId);
      for (const done of waiters.get(run.conversationId) ?? []) done(run.status);
      waiters.delete(run.conversationId);
      void checkWork.ended(run.conversationId, run.runId, run.status).catch((error: Error) => emit({ type: "error", message: `Check before done: ${error.message}` }));
    },
    deleted: (id) => { search.forget(id); inbox.forget({ conversationId: id }); keepWarm.forget(id); },
  });

  const settings = () => crew.settings();
  handle("desktop:crew-search", (query: unknown, options: unknown) => {
    if (typeof query !== "string") throw new Error("Invalid search.");
    const { limit, conversationId } = (options ?? {}) as { limit?: unknown; conversationId?: unknown };
    return search.search(query, { ...(typeof limit === "number" ? { limit } : {}), ...(typeof conversationId === "string" ? { conversationId } : {}) });
  });
  handle("desktop:crew-save-folder", (id: string, folder: unknown) => folders.saveFolder(id, folder));
  handle("desktop:crew-remove-folder", (id: string, folderId: unknown) => folders.removeFolder(id, folderId));
  handle("desktop:crew-move-folder", (id: string, folderId: unknown, by: unknown) => folders.moveFolder(id, folderId, by));
  handle("desktop:crew-set-thread-meta", (chat: CrewChat, meta: unknown) => folders.setThreadMeta(chat, meta));
  handle("desktop:crew-archive-threads", (chats: unknown) => folders.archiveThreads(chats));
  handle("desktop:crew-delete-threads", (chats: unknown) => folders.deleteThreads(chats));
  handle("desktop:crew-name-threads", (chats: unknown) => folders.nameThreads(chats));
  handle("desktop:crew-inbox", () => inbox.list());
  handle("desktop:crew-inbox-read", (id: string, read: boolean) => inbox.read(id, read));
  handle("desktop:crew-inbox-read-all", () => inbox.readAll());
  handle("desktop:crew-inbox-done", (id: string) => inbox.done(id));
  handle("desktop:crew-places", () => places.check());
  handle("desktop:crew-add-place", () => places.add());
  handle("desktop:crew-save-place", (id: string, change: { name?: string; color?: never }) => places.save(id, change));
  handle("desktop:crew-remove-place", async (id: string) => {
    const place = places.list().places.find((entry) => entry.id === id);
    if (!place || !places.remove(id)) return false;
    // Bots working there move to their private folders; the files stay where they are.
    for (const entry of crew.roster().bots) {
      if (entry.settings.folder.kind === "project" && entry.settings.folder.path === place.path) await crew.patchBot(entry.id, { settings: { folder: { kind: "private" } } });
    }
    return true;
  });
  handle("desktop:crew-places-together", (together: boolean) => places.setTogether(together));
  handle("desktop:crew-holds", (channelId: string): CrewHold[] => holds.list(checkedId(channelId)));
  handle("desktop:crew-hold", async (channelId: string, botId: string, held: boolean) => {
    holds.set(checkedId(channelId), checkedId(botId), held);
    // Stopping the member answering now ends its turn; the rest of the channel keeps its messages.
    const channel = crew.roster().channels.find((entry) => entry.id === channelId);
    const active = channel && service.activeState().find((run) => run.conversationId === channel.conversationId);
    if (held && channel && active && crew.speakerOf(channel.conversationId, active.runId) === botId) await service.stop(channel.conversationId);
  });
  handle("desktop:crew-save-crew-settings", (change: unknown) => crew.saveSettings({ ...settings(), ...(change as object) }));
  handle("desktop:crew-set-turn-limit", (conversationId: unknown, minutes: unknown) => crew.setTurnLimit(conversationId, minutes));
  handle("desktop:crew-set-chief", (botId: unknown) => crew.setChief(botId));
  const record = (id: string) => crew.bot(checkedId(id));
  handle("desktop:crew-soul", (id: string) => soul.check(record(id)));
  handle("desktop:crew-resolve-soul", async (id: string, use: "file" | "saved", revision: string) => {
    if (use !== "file" && use !== "saved") throw new Error("Choose the file or the saved version.");
    const result = await soul.resolve(record(id), use, revision);
    if (result.personality !== undefined) await crew.patchBot(id, { personality: result.personality });
    return soul.check(record(id));
  });
  handle("desktop:crew-reveal-soul", async (id: string) => { await soul.written(record(id)); soul.reveal(id); });
  handle("desktop:crew-bot-history", (id: string) => soul.history(checkedId(id)));
  handle("desktop:crew-undo-change", async (id: string, changeId: string, revision: string) => {
    const undone = await soul.undo(record(id), changeId, revision);
    await crew.patchBot(id, undone.field === "model" ? { model: undone.before } : { personality: undone.before });
  });
  handle("desktop:crew-prompt-preview", (id: string) => {
    const subject = record(id);
    const rules = crew.settings().rules;
    return promptSections({ bot: subject, rules, replyStyle: everyBotRules("", subject), features: [], app: botInstructions({ ...subject, personality: "" }) });
  });

  return {
    searchMessages: async (query, options) => search.search(query, options),
    renameConversation: async (id, title) => {
      const chat = crew.chatFor(id);
      if (chat?.kind === "bot") await crew.renameThread({ ...chat, thread: id }, title);
      else throw new Error("Only a bot's threads can be renamed.");
    },
    setMainThread: (chat) => crew.setMainThread(chat),
    newThread: (botId) => crew.newThread(botId),
    threadFolders: { save: (botId, folder) => folders.saveFolder(botId, folder), setMeta: (chat, meta) => folders.setThreadMeta(chat, meta) },
    waitForRun: async (conversationId, signal) => {
      const status = await waitForEnd(conversationId, signal);
      return { status, text: await lastAnswer(conversationId) };
    },
    postInbox: async (item) => inbox.post({ ...item, kind: item.kind === "failed" ? "failed" : "messaged" }),
    queue: { list: () => runs.list(), cancel: (id) => runs.cancel(id), adopt: (items) => runs.adopt(items), wake: () => runs.wake() },
    pause: { bot: (botId, paused) => crew.setFlags({ kind: "bot", id: botId }, { paused }), all: (paused) => crew.pauseAll(paused) },
  };
}
