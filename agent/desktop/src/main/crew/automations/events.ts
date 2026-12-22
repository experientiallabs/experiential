/**
 * GP-20: named events. An `event` automation answers every event of its name, from a bot's
 * automation_event tool or a loopback POST to /events/<name>. An event with an id is taken once:
 * the same id again within seven days is a duplicate. Each automation keeps at most 32 waiting runs.
 */
import type { AutomationEngine } from "./engine.js";
import { EVENT_NAME, type AutomationStore } from "./store.js";
import { EVENT_LIMITS } from "./types.js";

const DAY = 86_400_000;
const EVENT_TEXT = 16_000;

export interface EventResult { started: number; duplicate: boolean; full: number }

export class EventBus {
  constructor(private readonly store: AutomationStore, private readonly engine: AutomationEngine, private readonly now: () => number, private readonly changed: () => void) {}

  async emit(name: unknown, input: { id?: unknown; data?: unknown } = {}): Promise<EventResult> {
    if (typeof name !== "string" || !EVENT_NAME.test(name)) throw new Error("Name the event with letters, digits, dots, dashes or underscores, like deploy.done.");
    const now = this.now();
    this.store.eventIds = this.store.eventIds.filter((entry) => now - entry.at < EVENT_LIMITS.dedupeDays * DAY);
    const id = typeof input.id === "string" && input.id.trim() ? `${name.toLowerCase()}:${input.id.trim().slice(0, 200)}` : null;
    if (id && this.store.eventIds.some((entry) => entry.id === id)) return { started: 0, duplicate: true, full: 0 };
    if (id) this.store.eventIds.push({ id, at: now });
    const text = [`Event: ${name}`, input.data === undefined ? "" : typeof input.data === "string" ? input.data : JSON.stringify(input.data, null, 2)].filter(Boolean).join("\n").slice(0, EVENT_TEXT);
    let started = 0, full = 0;
    for (const automation of this.store.automations) {
      if (automation.kind !== "event" || !automation.enabled || automation.eventName !== name.toLowerCase()) continue;
      try { await this.engine.fire(automation, "event", now, text); started += 1; } catch (error) {
        if ((error as { code?: string }).code === "too-many") full += 1; else throw error;
      }
    }
    await this.store.saveCalls();
    this.changed();
    return { started, duplicate: false, full };
  }
}
