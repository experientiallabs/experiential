import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import type { RunEndStatus } from "../../../src/runner/protocol.js";
import type { FollowUp } from "../shared.js";
import { writeJson } from "./storage.js";

/** The most follow-ups the classic app keeps; more would only hide that something is stuck. */
export const MAX_FOLLOW_UPS = 200;
/** Waiting follow-ups of one conversation that start together as one turn (as in Crew's queue). */
export const MAX_COALESCED = 30;
/** The longest message a turn takes (the service's limit). */
const MAX_TURN_TEXT = 100_000;

/** The parts of the app the follow-ups drive. Injected so they can be tested without Electron. */
export interface FollowUpHost {
  /** The conversation is running, starting, or waiting for a run slot. */
  isWorking(conversationId: string): boolean;
  /** Hands text to a running turn; false when nothing runs there. */
  steer(conversationId: string, text: string): Promise<boolean>;
  /** Starts a turn of the conversation with this message and model. */
  start(conversationId: string, text: string, model: string): Promise<unknown>;
  changed(items: FollowUp[]): void;
  report(problem: string): void;
}

const isFollowUp = (value: unknown): value is FollowUp => {
  const item = value as FollowUp;
  return !!item && typeof item.id === "string" && typeof item.conversationId === "string" && typeof item.text === "string"
    && typeof item.model === "string" && Number.isFinite(item.since) && ["busy", "stopped", "failed"].includes(item.reason);
};
const message = (error: unknown) => (error as Error).message.replace(/^Error invoking remote method '[^']+': (Error: )?/, "");

/**
 * The classic app's follow-ups: messages queued while a conversation's turn runs, started after it
 * ends, with the same rules as Crew's run scheduler (one steering model): consecutive follow-ups of a
 * conversation start together as one turn, a turn the person stopped holds them until the next send
 * or Send next, any of them can be sent into the running turn instead, and a failed start stays
 * listed with its problem. Saved, so they survive a restart.
 */
export class FollowUps {
  private items: FollowUp[] = [];
  private draining: Promise<void> | null = null;
  private again = false;
  /** Follow-ups being sent into a running turn: no drain starts them (or the ones after them) until the turn answers. */
  private readonly steering = new Set<FollowUp>();
  private writing: Promise<unknown> = Promise.resolve();
  constructor(private readonly file: string, private readonly host: FollowUpHost) {}

  async load(): Promise<void> {
    try {
      const saved = JSON.parse(await readFile(this.file, "utf8")) as unknown;
      if (Array.isArray(saved)) this.items = saved.filter(isFollowUp).slice(0, MAX_FOLLOW_UPS);
    } catch { /* No saved follow-ups, or a damaged file: nothing waits. */ }
    // Waiting ones from a session that ended start when the person opens their conversation and sends, or presses Send next.
    for (const item of this.items) if (item.reason === "busy") item.reason = "stopped";
  }

  list(): FollowUp[] { return structuredClone(this.items); }

  private save(): Promise<void> {
    const items = this.list();
    this.host.changed(items);
    const write = this.writing.then(() => writeJson(this.file, items));
    this.writing = write.catch(() => {});
    return write;
  }

  /** Queues a message for after the conversation's turn. A queue the person stopped stays stopped behind it. */
  async add(conversationId: string, text: string, model: string): Promise<FollowUp> {
    if (typeof conversationId !== "string" || !conversationId) throw new Error("Choose the conversation to queue a message in.");
    if (typeof text !== "string" || !text.trim() || text.length > 100_000) throw new Error("Write a message to queue.");
    if (typeof model !== "string" || !model) throw new Error("Choose a model.");
    if (this.items.length >= MAX_FOLLOW_UPS) throw new Error("Too many messages are waiting. Remove some before queueing more.");
    const stopped = this.items.some((item) => item.conversationId === conversationId && item.reason === "stopped");
    const item: FollowUp = { id: randomUUID(), conversationId, text, model, since: Date.now(), reason: stopped ? "stopped" : "busy" };
    this.items.push(item);
    await this.save();
    this.wake();
    return structuredClone(item);
  }

  private item(id: string): FollowUp {
    const item = typeof id === "string" ? this.items.find((entry) => entry.id === id) : undefined;
    if (!item) throw new Error("This message is no longer waiting.");
    return item;
  }

  async remove(id: string): Promise<void> {
    const item = this.item(id);
    this.items = this.items.filter((entry) => entry !== item);
    await this.save();
    // The removed one may have held the ones after it.
    this.wake();
  }

  /** Sends a waiting message now: into the running turn when one runs, else first in line as a new turn. */
  async steer(id: string): Promise<void> {
    const item = this.item(id);
    if (this.steering.has(item)) return;
    let delivered = false;
    const attempted = this.host.isWorking(item.conversationId);
    if (attempted) {
      this.steering.add(item);
      try { delivered = await this.host.steer(item.conversationId, item.text); } finally { this.steering.delete(item); }
    }
    if (delivered) {
      this.items = this.items.filter((entry) => entry !== item);
      await this.save();
      return;
    }
    // Removed (or its conversation deleted) while the send was unanswered: it stays gone.
    if (!this.items.includes(item)) return;
    // The person stopped the turn while the send was unanswered: the queue stays stopped behind it.
    if (attempted && item.reason === "stopped") return;
    // Not delivered: a drain that ran meanwhile skipped it, so it is still here to start first.
    this.items = [item, ...this.items.filter((entry) => entry !== item)];
    this.release(item.conversationId);
    await this.save();
    this.wake();
    await this.draining;
  }

  /** Lets a stopped or failed queue go on (Send next, or a new message sent in the conversation). */
  async resume(conversationId: string): Promise<void> {
    if (!this.release(conversationId)) return;
    await this.save();
    this.wake();
    await this.draining;
  }
  private release(conversationId: string): boolean {
    let changed = false;
    for (const item of this.items) {
      if (item.conversationId !== conversationId || item.reason === "busy") continue;
      item.reason = "busy"; delete item.problem; changed = true;
    }
    return changed;
  }

  /** A run ended. A run the person stopped holds its conversation's follow-ups until they say go on. */
  ended(conversationId: string, status?: RunEndStatus): void {
    if (status === "aborted") {
      let changed = false;
      for (const item of this.items) if (item.conversationId === conversationId && item.reason === "busy") { item.reason = "stopped"; changed = true; }
      if (changed) void this.save().catch((error) => this.host.report(message(error)));
      return;
    }
    this.wake();
  }

  /** The conversation was deleted: its follow-ups go with it. */
  async forget(conversationId: string): Promise<void> {
    const before = this.items.length;
    this.items = this.items.filter((item) => item.conversationId !== conversationId);
    if (this.items.length !== before) await this.save();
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

  /** Starts the follow-ups of every conversation that no longer works, oldest first. */
  private async drain(): Promise<void> {
    const starts: { conversationId: string; text: string; model: string }[] = [];
    // A follow-up that failed or waits for the person holds the ones after it in its conversation: they run in order.
    const held = new Set<string>();
    for (const item of [...this.items]) {
      if (!this.items.includes(item)) continue;
      if (this.steering.has(item)) { held.add(item.conversationId); continue; }
      if (item.reason !== "busy") { held.add(item.conversationId); continue; }
      if (held.has(item.conversationId) || this.host.isWorking(item.conversationId)) continue;
      if (starts.some((start) => start.conversationId === item.conversationId)) continue;
      // The next follow-ups of the same conversation and model start with it as one turn.
      const group = [item];
      for (const next of this.items.slice(this.items.indexOf(item) + 1)) {
        if (group.length >= MAX_COALESCED || next.conversationId !== item.conversationId) break;
        if (next.reason !== "busy" || next.model !== item.model) break;
        // Never more than one message may hold (the send limit): the rest start in the next turn.
        if (group.reduce((length, entry) => length + entry.text.length + 2, next.text.length) > MAX_TURN_TEXT) break;
        group.push(next);
      }
      this.items = this.items.filter((entry) => !group.includes(entry));
      starts.push({ conversationId: item.conversationId, text: group.map((entry) => entry.text).join("\n\n"), model: item.model });
    }
    if (!starts.length) return;
    await this.save();
    await Promise.all(starts.map(async (start) => {
      try { await this.host.start(start.conversationId, start.text, start.model); } catch (error) {
        const problem = message(error);
        if (problem === "Stopped before it started.") return;
        this.items.unshift({ id: randomUUID(), ...start, since: Date.now(), reason: "failed", problem });
        await this.save();
        this.host.report(`A queued message could not start: ${problem}`);
      }
    }));
  }
}
