import { untrustedText } from "../../../../../src/runner/untrusted-text.js";
import { createHash, randomUUID } from "node:crypto";
import { withoutOutbound } from "../../connector-session.js";
import type { CrewChat, CrewRoster } from "../../../crew-types.js";
import type { CrewConnectorSession } from "../../crew-features/types.js";
import { conversationOf, type AutomationEngine } from "./engine.js";
import type { AutomationStore } from "./store.js";
import type { AppEventSettings, AppEventSource, Automation } from "./types.js";

const EVENT_TEXT = 12_000;

/** A-1082: the session of the chosen account, or the connector's first one when none was chosen. */
export function chosenSession(sessions: readonly CrewConnectorSession[], app: Pick<AppEventSettings, "connectorId" | "connectionId">): CrewConnectorSession | undefined {
  const own = sessions.filter((session) => session.id === app.connectorId);
  return app.connectionId ? own.find((session) => session.account?.connectionId === app.connectionId) : own[0];
}
/** Tool names of an added account carry its slot (`name__slot`): the same tool, under either name. */
const baseName = (name: string) => name.replace(/__[a-z0-9-]+$/, "");
function toolFor(entry: CrewConnectorSession, name: string) {
  return entry.session.tools.find((candidate) => candidate.name === name) ?? entry.session.tools.find((candidate) => baseName(candidate.name) === baseName(name));
}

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

  /**
   * The connectors this bot or channel may use, with the tools that only read, one entry per
   * connector: its tools are the first account's, and every account it holds is listed (A-1082).
   */
  sources(chat: CrewChat): Promise<AppEventSource[]> {
    return this.open(chat, async (sessions) => {
      const byConnector = new Map<string, AppEventSource>();
      for (const entry of sessions) {
        const known = byConnector.get(entry.id);
        if (known) { if (entry.account) known.accounts.push(entry.account); continue; }
        byConnector.set(entry.id, {
          connectorId: entry.id, connectorName: entry.name, accounts: entry.account ? [entry.account] : [],
          tools: entry.session.tools.filter((tool) => tool.readOnly).map((tool) => ({ name: tool.name, description: tool.description.slice(0, 200) })),
        });
      }
      return [...byConnector.values()].filter((source) => source.tools.length);
    });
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
        const entry = chosenSession(sessions, app);
        if (!entry) {
          throw new Error(app.connectionId && sessions.some((session) => session.id === app.connectorId)
            ? `The ${app.connectorName} account ${app.accountLabel ? `"${app.accountLabel}" ` : ""}this automation checks is not available to this bot. Reconnect it in Settings or choose another account.`
            : `${app.connectorName} is not connected to this bot. Reconnect it in Settings, then turn this automation back on.`);
        }
        const tool = toolFor(entry, app.tool);
        if (!tool?.readOnly) throw new Error(`${app.connectorName} no longer offers ${app.tool} as a read-only tool.`);
        // Polling only reads, and the user chose this tool when setting the automation up.
        const answer = await entry.session.call(tool.name, app.args, this.abort.signal, withoutOutbound);
        // A connector answer may carry pictures beside its text; the poll compares the text.
        return typeof answer === "string" ? answer : answer.text;
      });
      // The untrusted-data fence carries a fresh id each call: the digest reads only the answer inside it.
      const digest = createHash("sha256").update(untrustedText(output)).digest("hex");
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
      // GP-19: a missing account needs a reconnect; an app that keeps answering with an error says its error.
      const message = (error as Error).message;
      if (/reconnect|not connected|not available/i.test(message)) automation.needs = { reason: "reconnect", detail: message.slice(0, 300), since: now };
      else if (automation.failures >= 3) automation.needs = { reason: "app-refused", detail: message.slice(0, 300), since: now };
      await this.store.saveAutomations();
      throw error;
    } finally { this.host.changed(); }
  }
}
