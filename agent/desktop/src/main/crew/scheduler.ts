import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type { Conversation, CrewQueueItem, CrewQueueReason, CrewStagedFile, SkillRef } from "../../shared.js";
import type { RunEndStatus } from "../../../../src/runner/protocol.js";
import type { CrewRosterStore, CrewRunPlan, CrewScheduler, CrewSendOptions, CrewStartExtras } from "../crew.js";
import { ID } from "../crew-roster.js";
import { writeJson } from "../storage.js";

/** The most waiting messages Crew keeps; more would only hide that something is stuck. */
export const MAX_QUEUE = 500;
/** Waiting messages of one conversation that start together as one turn. */
export const MAX_COALESCED = 30;
/** Send ids remembered to spot a retried send. */
export const MAX_SEND_IDS = 1000;

/** The parts of the app the scheduler drives. Injected so it can be tested without Electron. */
export interface CrewRunHost {
  /** The conversation is running, starting, or waiting for one of the app's run slots. */
  isWorking(conversationId: string): boolean;
  stop(conversationId: string): Promise<void>;
  /** Hands text to a running turn; false when nothing runs there. */
  steer(conversationId: string, text: string): Promise<boolean>;
  conversation(conversationId: string): Conversation;
  /** The waiting messages changed. */
  changed(items: CrewQueueItem[]): void;
  /** A message could not start; shown in the window. */
  report(problem: string): void;
  /** Copies a message's staged files into its conversation's folder; their paths there. */
  deliver?(conversationId: string, staged: readonly CrewStagedFile[]): Promise<string[]>;
  /** The staged copies of files a started message delivered. */
  discard?(staged: readonly CrewStagedFile[]): void;
}

const REASONS: readonly CrewQueueReason[] = ["paused", "cap", "stopped", "busy", "limit", "failed"];
const isStaged = (value: unknown): value is CrewStagedFile[] => Array.isArray(value)
  && value.every((file: CrewStagedFile) => !!file && typeof file.id === "string" && typeof file.name === "string" && typeof file.bytes === "number" && typeof file.mimeType === "string");
/** The words a steered message's files add, so the running turn knows where they are. */
const filesNote = (paths: readonly string[]) => paths.length ? `\n\n(Attached files, in the working directory: ${paths.join(", ")})` : "";

const message = (error: unknown) => (error as Error).message;

function isItem(value: unknown): value is CrewQueueItem {
  const item = value as CrewQueueItem;
  return !!item && typeof item === "object" && typeof item.id === "string" && ID.test(item.id) && ID.test(item.conversationId) && ID.test(item.botId)
    && (item.chat?.kind === "bot" || item.chat?.kind === "channel") && ID.test(item.chat.id) && typeof item.prompt === "string"
    && REASONS.includes(item.reason) && Number.isFinite(item.since) && (item.staged === undefined || isStaged(item.staged));
}

/**
 * Crew's run scheduler. Bots work in parallel: each bot runs up to its thread limit of
 * conversations at once (its threads and its turns in channels), and turns of one conversation
 * never overlap. A message that cannot start yet waits here with the reason, saved so it survives
 * Stop and a restart, and starts as soon as the reason clears. Several waiting messages of one
 * conversation start together as one turn. The app's own run limit still applies after this.
 */
export class CrewRuns implements CrewScheduler {
  private items: CrewQueueItem[] = [];
  /** Conversations this scheduler started, with the bot answering in each, until their run ends. */
  private readonly running = new Map<string, string>();
  /** Channel turns a feature started (rooms), with the member answering: they count toward its thread limit. */
  private readonly turns = new Map<string, string>();
  /** Conversations the person stopped: their waiting messages wait for the next send or Send next. */
  private readonly stopped = new Set<string>();
  /** Conversations this scheduler stops itself (a restart, a pause): their end does not stop the queue. */
  private readonly stopping = new Set<string>();
  private draining: Promise<void> | null = null;
  private again = false;
  private writing: Promise<unknown> = Promise.resolve();
  /** Recent send ids, with the message each started, oldest first. */
  private readonly sends = new Map<string, { prompt: string; conversationId: string }>();
  /** The separate messages a starting turn joined, by conversation, until the chat records them on the run (`takeParts`). */
  private readonly parts = new Map<string, string[]>();
  constructor(private readonly root: string, private readonly roster: CrewRosterStore, private readonly host: CrewRunHost) {}

  async load(): Promise<void> {
    try {
      const saved = JSON.parse(await readFile(join(this.root, "queue.json"), "utf8")) as unknown;
      if (Array.isArray(saved)) this.items = saved.filter(isItem).slice(0, MAX_QUEUE);
    } catch { /* No saved queue, or a damaged one: nothing waits. */ }
    // A queue the person stopped stays stopped across a restart.
    for (const item of this.items) if (item.reason === "stopped") this.stopped.add(item.conversationId);
  }

  /**
   * Takes over messages another queue kept (an older version's chat queue or held messages), after
   * the ones already waiting. A `stopped` message keeps its conversation's queue stopped.
   */
  async adopt(items: readonly CrewQueueItem[]): Promise<number> {
    const taken = items.filter(isItem).slice(0, Math.max(0, MAX_QUEUE - this.items.length)).map((item) => structuredClone(item));
    if (!taken.length) return 0;
    for (const item of taken) if (item.reason === "stopped") this.stopped.add(item.conversationId);
    this.items.push(...taken);
    await this.save();
    this.wake();
    return taken.length;
  }

  list(): CrewQueueItem[] { return structuredClone(this.items); }

  private save(): Promise<void> {
    const items = this.list();
    this.host.changed(items);
    const write = this.writing.then(() => writeJson(join(this.root, "queue.json"), items));
    this.writing = write.catch(() => {});
    return write;
  }

  /** How many conversations a bot answers in right now, through this scheduler. */
  private answering(botId: string): number {
    let count = 0;
    for (const bot of this.running.values()) if (bot === botId) count += 1;
    for (const [conversation, bot] of this.turns) if (bot === botId && !this.running.has(conversation)) count += 1;
    return count;
  }
  private busy(conversationId: string): boolean {
    return this.running.has(conversationId) || this.turns.has(conversationId) || this.host.isWorking(conversationId);
  }
  /** Whether a bot runs as many conversations as its thread limit allows: a channel turn waits for it ("busy"). */
  atLimit(botId: string): boolean {
    const bot = this.roster.roster().bots.find((entry) => entry.id === botId);
    return !!bot && this.answering(botId) >= this.roster.threadLimit(bot);
  }
  /** A channel turn a feature started outside the queue (rooms): it holds its member's slot until it ends. */
  turnStarted(conversationId: string, botId: string): () => void {
    this.turns.set(conversationId, botId);
    // A turn that could not start gives its slot back.
    return () => { if (this.turns.get(conversationId) === botId) { this.turns.delete(conversationId); this.wake(); } };
  }
  /** Why a planned message cannot start now, or null. `ahead` are the messages before it. */
  private hold(plan: CrewRunPlan, ahead: readonly CrewQueueItem[]): CrewQueueReason | null {
    // An archived bot holds its messages like a paused one; restoring it lets them start.
    if (plan.speaker.paused || plan.speaker.archivedAt !== null) return "paused";
    if (this.roster.capped(plan)) return "cap";
    if (this.stopped.has(plan.conversationId)) return "stopped";
    if (this.busy(plan.conversationId) || ahead.some((item) => item.conversationId === plan.conversationId)) return "busy";
    if (this.answering(plan.speaker.id) >= this.roster.threadLimit(plan.speaker)) return "limit";
    return null;
  }

  /**
   * Starts a message now, or keeps it waiting with its reason. A message sent while its
   * conversation works waits for the turn to end (`queue`, the default), goes into the running turn
   * (`steer`), or stops that turn and starts first (`restart`, which also ends work the turn handed
   * to teammates). The same `sendId` sent again starts the message once. A send also lets a queue
   * the person stopped go on. `options.outcome` hears what happened to the message.
   */
  async submit(plan: CrewRunPlan, skill: SkillRef | undefined, options: CrewSendOptions = {}, extras: CrewStartExtras = {}): Promise<Conversation> {
    const { mode = "queue", sendId } = options;
    const told = options.outcome ?? (() => {});
    if (!["queue", "steer", "restart"].includes(mode)) throw new Error("Choose how to send this message.");
    if (sendId !== undefined) {
      if (typeof sendId !== "string" || !/^[\w-]{8,80}$/.test(sendId)) throw new Error("Invalid send id.");
      const known = this.sends.get(sendId);
      if (known) {
        if (known.prompt !== plan.prompt || known.conversationId !== plan.conversationId) throw new Error("This send id already belongs to another message.");
        return this.host.conversation(known.conversationId);
      }
      this.sends.set(sendId, { prompt: plan.prompt, conversationId: plan.conversationId });
      if (this.sends.size > MAX_SEND_IDS) this.sends.delete(this.sends.keys().next().value!);
    }
    // A send lets the person's stopped queue go on: what waited starts first.
    if (this.stopped.delete(plan.conversationId)) this.wake();
    // Wait for a drain in progress, so a message sent now never jumps ahead of one that just woke.
    await this.draining;
    // Another model or a skill starts a turn of its own; a message (with its files) may go into the running one.
    if (mode === "steer" && !skill && !extras.model && !extras.effort && this.busy(plan.conversationId) && await this.steerInto(plan.conversationId, plan.prompt, extras)) {
      told({ delivered: "steered" });
      return this.host.conversation(plan.conversationId);
    }
    if (mode === "restart" && this.busy(plan.conversationId)) {
      const item: CrewQueueItem = { id: randomUUID(), chat: plan.chat, conversationId: plan.conversationId, botId: plan.speaker.id, prompt: plan.prompt,
        ...(skill ? { skill } : {}), ...extras, reason: "busy", since: Date.now() };
      const first = this.items.findIndex((entry) => entry.conversationId === plan.conversationId);
      this.items.splice(first < 0 ? this.items.length : first, 0, item);
      await this.save();
      this.stopping.add(plan.conversationId);
      await this.host.stop(plan.conversationId);
      told({ delivered: "queued", id: item.id });
      return this.host.conversation(plan.conversationId);
    }
    // An automation's message never takes a slot a person's message for the same bot waits for: it goes behind it.
    const personWaits = plan.origin === "feature" && this.items.some((item) => item.botId === plan.speaker.id && item.origin !== "feature" && item.reason === "limit");
    const reason = this.hold(plan, this.items.filter((item) => item.reason !== "failed")) ?? (personWaits ? "limit" : null);
    if (reason === null) {
      const conversation = await this.launch(plan, skill, extras);
      told({ delivered: "started" });
      return conversation;
    }
    if (this.items.length >= MAX_QUEUE) throw new Error("Too many messages are waiting. Remove some before sending more.");
    const item: CrewQueueItem = { id: randomUUID(), chat: plan.chat, conversationId: plan.conversationId, botId: plan.speaker.id, prompt: plan.prompt,
      ...(skill ? { skill } : {}), ...extras, reason, since: Date.now(), ...(plan.origin === "feature" ? { origin: "feature" as const } : {}) };
    this.items.push(item);
    await this.save();
    told({ delivered: "queued", id: item.id });
    return this.host.conversation(plan.conversationId);
  }

  /** Hands text (and its files, delivered first) to a running turn; false when nothing runs there. */
  private async steerInto(conversationId: string, text: string, extras: Pick<CrewStartExtras, "attachments" | "staged">): Promise<boolean> {
    const delivered = extras.staged?.length && this.host.deliver ? await this.host.deliver(conversationId, extras.staged) : [];
    const steered = await this.host.steer(conversationId, `${text}${filesNote([...extras.attachments ?? [], ...delivered])}`);
    if (steered && extras.staged?.length) this.host.discard?.(extras.staged);
    return steered;
  }

  private async launch(plan: CrewRunPlan, skill: SkillRef | undefined, extras: CrewStartExtras = {}): Promise<Conversation> {
    this.running.set(plan.conversationId, plan.speaker.id);
    try {
      // Staged files land in the conversation's folder only now, when the message starts.
      const delivered = extras.staged?.length && this.host.deliver ? await this.host.deliver(plan.conversationId, extras.staged) : [];
      const attachments = [...extras.attachments ?? [], ...delivered];
      const conversation = await this.roster.start(plan, skill, { ...(attachments.length ? { attachments } : {}), ...(extras.model ? { model: extras.model } : {}), ...(extras.effort ? { effort: extras.effort } : {}) });
      if (extras.staged?.length) this.host.discard?.(extras.staged);
      return conversation;
    } catch (error) {
      this.running.delete(plan.conversationId);
      this.parts.delete(plan.conversationId);
      throw error;
    }
  }

  /**
   * The messages the run starting now in this conversation joined (two or more queued sends start as
   * one turn), once: the chat records them on the run so each shows as its own message. Undefined for
   * a run that started from one message.
   */
  takeParts(conversationId: string): string[] | undefined {
    const parts = this.parts.get(conversationId);
    this.parts.delete(conversationId);
    return parts;
  }

  /**
   * A run ended: its conversation and its bot's slot are free. A run the person stopped (aborted,
   * not by this scheduler) stops the conversation's queue until the next send or Send next.
   */
  ended(conversationId: string, status?: RunEndStatus): void {
    this.running.delete(conversationId);
    this.turns.delete(conversationId);
    const ours = this.stopping.delete(conversationId);
    if (status === "aborted" && !ours && this.items.some((item) => item.conversationId === conversationId && item.reason !== "failed")) this.stopped.add(conversationId);
    this.wake();
  }

  /** Lets a stopped queue go on (Send next). */
  resume(conversationId: string): void {
    this.stopped.delete(conversationId);
    this.wake();
  }

  wake(): void {
    if (this.draining) { this.again = true; return; }
    this.draining = (async () => {
      do {
        this.again = false;
        await this.drain().catch((error) => this.host.report(message(error)));
      } while (this.again);
    })().finally(() => { this.draining = null; });
  }

  /**
   * Starts every waiting message that can start, oldest first, and updates the others' reasons. A
   * person's messages go first: an automation's message waiting for the same bot starts after them.
   */
  private async drain(): Promise<void> {
    let changed = false;
    const waiting: CrewQueueItem[] = [];
    const starts: { plan: CrewRunPlan; skill?: SkillRef; extras: CrewStartExtras }[] = [];
    for (const item of [...this.items.filter((entry) => entry.origin !== "feature"), ...this.items.filter((entry) => entry.origin === "feature")]) {
      if (!this.items.includes(item)) continue;
      if (item.reason === "failed") continue;
      let plan: CrewRunPlan;
      try {
        plan = this.roster.plan(item.chat, item.prompt);
        // A message sent in a fork stays in that fork.
        if (item.fork) plan = { ...plan, conversationId: item.conversationId };
      } catch (error) {
        Object.assign(item, { reason: "failed", problem: message(error) });
        changed = true;
        continue;
      }
      const reason = this.hold(plan, waiting);
      if (reason !== null) {
        if (item.reason !== reason || item.botId !== plan.speaker.id) { item.reason = reason; item.botId = plan.speaker.id; changed = true; }
        waiting.push(item);
        continue;
      }
      // The next messages of the same conversation start with it as one turn.
      const group = [item];
      for (const next of this.items.slice(this.items.indexOf(item) + 1)) {
        if (group.length >= MAX_COALESCED || next.reason === "failed" || next.conversationId !== item.conversationId) break;
        // A message with its own files, model or fork starts as its own turn.
        if (next.skill || item.skill || next.attachments?.length || item.attachments?.length || next.staged?.length || item.staged?.length
          || next.model || item.model || next.effort || item.effort || next.fork || item.fork) break;
        group.push(next);
      }
      this.items = this.items.filter((entry) => !group.includes(entry));
      changed = true;
      plan = { ...plan, prompt: group.map((entry) => entry.prompt).join("\n\n") };
      // One turn for the model, but each message stays its own bubble in the chat.
      if (group.length > 1) this.parts.set(plan.conversationId, group.map((entry) => entry.prompt)); else this.parts.delete(plan.conversationId);
      // Counted now, so the messages after it see this bot's slot taken.
      this.running.set(plan.conversationId, plan.speaker.id);
      starts.push({ plan, ...(item.skill ? { skill: item.skill } : {}), extras: { ...(item.attachments ? { attachments: item.attachments } : {}),
        ...(item.staged ? { staged: item.staged } : {}), ...(item.model ? { model: item.model } : {}), ...(item.effort ? { effort: item.effort } : {}) } });
    }
    if (changed) await this.save();
    await Promise.all(starts.map(async ({ plan, skill, extras }) => {
      try { await this.launch(plan, skill, extras); } catch (error) {
        const problem = message(error).replace(/^Error invoking remote method '[^']+': (Error: )?/, "");
        if (problem === "Stopped before it started.") return;
        this.items.unshift({ id: randomUUID(), chat: plan.chat, conversationId: plan.conversationId, botId: plan.speaker.id, prompt: plan.prompt,
          ...(skill ? { skill } : {}), ...extras, reason: "failed", problem, since: Date.now() });
        await this.save();
        this.host.report(`A waiting message to ${plan.speaker.name} could not start: ${problem}`);
      }
    }));
  }

  /** Stops every turn this bot is running. Its waiting messages stay. */
  async halt(botId: string): Promise<void> {
    const conversations = [...this.running, ...this.turns].filter(([, bot]) => bot === botId).map(([conversation]) => conversation);
    for (const conversation of conversations) this.stopping.add(conversation);
    await Promise.all(conversations.map((conversation) => this.host.stop(conversation).catch(() => {})));
    // A bot that holds nothing anymore may have messages to relabel (paused, for example).
    this.wake();
  }

  async forget(match: { botId?: string; conversationId?: string }): Promise<void> {
    const before = this.items.length;
    this.items = this.items.filter((item) => !(match.botId !== undefined && item.botId === match.botId) && !(match.conversationId !== undefined && item.conversationId === match.conversationId)
      && !(match.botId !== undefined && item.chat.kind === "bot" && item.chat.id === match.botId));
    if (this.items.length !== before) await this.save();
  }

  private item(id: string): CrewQueueItem {
    const item = typeof id === "string" ? this.items.find((entry) => entry.id === id) : undefined;
    if (!item) throw new Error("This message is no longer waiting.");
    return item;
  }
  async cancel(id: string): Promise<void> {
    const item = this.item(id);
    this.items = this.items.filter((entry) => entry !== item);
    await this.save();
    this.wake();
  }
  /**
   * Sends a waiting message now: into its conversation's running turn when one runs (the agent
   * reads it at its next step), else as a new turn if nothing else holds it.
   */
  async steer(id: string): Promise<void> {
    const item = this.item(id);
    if (this.busy(item.conversationId) && !item.skill && !item.model && await this.steerInto(item.conversationId, item.prompt, item)) {
      this.items = this.items.filter((entry) => entry !== item);
      await this.save();
      return;
    }
    // Nothing to steer into: put it first in line for its conversation, which the person wants going.
    this.stopped.delete(item.conversationId);
    this.items = [item, ...this.items.filter((entry) => entry !== item)];
    if (item.reason === "failed") Object.assign(item, { reason: "busy", problem: undefined });
    await this.save();
    this.wake();
    await this.draining;
  }
  async retry(id: string): Promise<void> {
    const item = this.item(id);
    delete item.problem;
    item.reason = "busy";
    await this.save();
    this.wake();
    await this.draining;
  }
}
