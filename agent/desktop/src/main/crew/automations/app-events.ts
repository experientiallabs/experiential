import { createHash, randomUUID } from "node:crypto";
import type { CrewChat, CrewRoster } from "../../../crew-types.js";
import type { CrewConnectorSession } from "../../crew-features/types.js";
import { conversationOf, type AutomationEngine } from "./engine.js";
import type { AutomationStore } from "./store.js";
import type { AppEventSource, Automation } from "./types.js";

const EVENT_TEXT = 12_000;

/**
 * App events from connectors. No connector in the directory pushes events to an MCP client, so an
 * app event is a read-only connector tool polled at least every 15 minutes: a changed answer is a
 * new event, and the first answer only sets the baseline.
 */
export class AppEventPoller {
  private timer?: ReturnType<typeof setInterval>;
  private readonly polling = new Set<string>();
  private readonly abort = new AbortController();

  constructor(private readonly store: AutomationStore, private readonly engine: AutomationEngine, private readonly host: {
    now(): number; roster(): CrewRoster; changed(): void;
    connectorSessions(conversationId: string, signal: AbortSignal): Promise<CrewConnectorSession[]>;
  }) {}

  start(): void {
    this.timer = setInterval(() => void this.tick(), 60_000);
    this.timer.unref?.();
  }
  close(): void { clearInterval(this.timer); this.abort.abort(); }

  private async open<T>(chat: CrewChat, use: (sessions: CrewConnectorSession[]) => Promise<T>): Promise<T> {
    const conversationId = conversationOf(this.host.roster(), chat);
    if (!conversationId) throw new Error("That bot or channel no longer exists.");
    const signal = AbortSignal.any([this.abort.signal, AbortSignal.timeout(60_000)]);
    const sessions = await this.host.connectorSessions(conversationId, signal);
    try { return await use(sessions); } finally { await Promise.allSettled(sessions.map((entry) => entry.session.close())); }
  }

  /** The connectors this bot or channel may use, with the tools that only read. */
  sources(chat: CrewChat): Promise<AppEventSource[]> {
    return this.open(chat, async (sessions) => sessions.map((entry) => ({
      connectorId: entry.id, connectorName: entry.name,
      tools: entry.session.tools.filter((tool) => tool.readOnly).map((tool) => ({ name: tool.name, description: tool.description.slice(0, 200) })),
    })).filter((source) => source.tools.length));
  }

  async tick(): Promise<void> {
    const now = this.host.now();
    await Promise.all(this.store.automations.map(async (automation) => {
      if (automation.kind !== "app" || !automation.app || !automation.enabled || this.polling.has(automation.id)) return;
      if ((automation.app.lastPolledAt ?? 0) + automation.app.everyMinutes * 60_000 > now) return;
      this.polling.add(automation.id);
      try { await this.poll(automation, now); } catch { /* Recorded on the automation as needing the user. */ } finally { this.polling.delete(automation.id); }
    }));
  }

  /** Calls the watched tool once; a changed answer starts a run with it as the event. */
  async poll(automation: Automation, now = this.host.now()): Promise<"baseline" | "event" | "same"> {
    const app = automation.app!;
    try {
      const output = await this.open(automation.chat, async (sessions) => {
        const entry = sessions.find((session) => session.id === app.connectorId);
        if (!entry) throw new Error(`${app.connectorName} is not connected to this bot. Reconnect it in Settings, then turn this automation back on.`);
        const tool = entry.session.tools.find((candidate) => candidate.name === app.tool);
        if (!tool?.readOnly) throw new Error(`${app.connectorName} no longer offers ${app.tool} as a read-only tool.`);
        // Polling only reads, and the user chose this tool when setting the automation up.
        const answer = await entry.session.call(app.tool, app.args, this.abort.signal, async () => true);
        // A connector answer may carry pictures beside its text; the poll compares the text.
        return typeof answer === "string" ? answer : answer.text;
      });
      const digest = createHash("sha256").update(output).digest("hex");
      const previous = app.lastDigest;
      app.lastDigest = digest;
      app.lastPolledAt = now;
      if (automation.needs?.reason === "reconnect") delete automation.needs;
      await this.store.saveAutomations();
      if (!previous) return "baseline";
      if (previous === digest) return "same";
      const run = await this.engine.fire(automation, "app", now, `${app.connectorName} ${app.tool} now returns:\n${output.slice(0, EVENT_TEXT)}`);
      this.store.appEvents.push({ id: randomUUID(), automationId: automation.id, at: now, preview: output.slice(0, 400), runId: run.id, batched: (run.events ?? 1) > 1 });
      await this.store.saveEvents();
      return "event";
    } catch (error) {
      app.lastPolledAt = now;
      automation.failures += 1;
      if (automation.failures >= 3 || /reconnect|not connected/i.test((error as Error).message)) automation.needs = { reason: "reconnect", detail: (error as Error).message.slice(0, 300), since: now };
      await this.store.saveAutomations();
      throw error;
    } finally { this.host.changed(); }
  }
}
