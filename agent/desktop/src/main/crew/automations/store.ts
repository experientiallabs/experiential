import { createHash, randomBytes, randomUUID } from "node:crypto";
import type { CrewChat, CrewRoster } from "../../../crew-types.js";
import { checkedSchedule, isTimeZone } from "./schedule.js";
import { DEFAULT_GOAL_BUDGET, GOAL_LIMITS, MAX_PAYLOAD_FILTERS, type AppEventRecord, type PayloadFilter, type WebhookSettings, type Automation, type AutomationDraft, type AutomationRun, type AutomationSettings, type GoalBudget, type GoalRun, type ReclaimReport, type ScriptSettings, type Wait, type WebhookCall } from "./types.js";

/** The feature context's file access, so the store can be tested without the feature host. */
/** An event's name: what automation_event and /events/<name> carry. */
export const EVENT_NAME = /^[a-z0-9][a-z0-9._-]{0,63}$/i;

export interface JsonFiles {
  readJson<T>(file: string, fallback: T): Promise<T>;
  writeJson(file: string, value: unknown): Promise<void>;
  /** GP-20: keeps a copy of a file that could not be read beside it, before anything can overwrite it. Returns the copy's name. */
  copyAside?(file: string): Promise<string | null>;
}
/** Protects webhook secrets at rest where the OS offers it. */
export interface SecretBox { seal(value: string): string; open(value: string): string }
export const plainBox: SecretBox = { seal: (value) => `plain:${value}`, open: (value) => value.replace(/^plain:/, "") };

const STORE_VERSION = 1;
const MAX_AUTOMATIONS = 200;
const RUNS_PER_AUTOMATION = 50;
const MAX_RUNS = 1000;
const CALLS_PER_WEBHOOK = 100;
const UNDO_MS = 10 * 60_000;
export const DEFAULT_SETTINGS: AutomationSettings = { keepAwake: false, webhookPort: 0, notify: true, reclaim: "report", reclaimIdleDays: 7 };
const EVENTS_PER_AUTOMATION = 50;
/** GP-20: the shortest time between two progress-only writes of goals.json. */
export const PROGRESS_WRITE_MS = 5_000;
const MAX_GOALS = 200;
export const sourceHash = (source: string) => createHash("sha256").update(source).digest("hex");

/** Checks a goal budget from an editor or tool: whole numbers inside the limits. */
export function checkedBudget(value: Partial<GoalBudget> | undefined, base: GoalBudget): GoalBudget {
  const pick = (key: keyof GoalBudget, label: string) => integer(value?.[key] ?? base[key], 1, GOAL_LIMITS[key], label);
  return { maxTurns: pick("maxTurns", "Turns"), maxCredits: pick("maxCredits", "Credits"), maxMinutes: pick("maxMinutes", "Minutes") };
}

const text = (value: unknown, max: number, label: string, required = true): string => {
  if (value === undefined && !required) return "";
  if (typeof value !== "string") throw new Error(`${label} must be text.`);
  const trimmed = value.trim();
  if (required && !trimmed) throw new Error(`Write the ${label.toLowerCase()}.`);
  if (trimmed.length > max) throw new Error(`${label} is longer than ${max} characters.`);
  return trimmed;
};
const integer = (value: unknown, min: number, max: number, label: string): number => {
  if (typeof value !== "number" || !Number.isInteger(value) || value < min || value > max) throw new Error(`${label} must be a whole number from ${min} to ${max}.`);
  return value;
};

/** Automations, their run history, webhook calls, waits and webhook secrets, in the feature's data folder. */
export class AutomationStore {
  automations: Automation[] = [];
  runs: AutomationRun[] = [];
  calls: WebhookCall[] = [];
  waits: Wait[] = [];
  appEvents: AppEventRecord[] = [];
  goals: GoalRun[] = [];
  reclaim: ReclaimReport | null = null;
  settings: AutomationSettings = { ...DEFAULT_SETTINGS };
  missed = 0;
  /** Delivery ids seen by webhooks, newest last, so a retried delivery starts one run. */
  deliveries: string[] = [];
  /** GP-20: event ids already received, with when, kept seven days. */
  eventIds: { id: string; at: number }[] = [];
  /** Set when a file could not be read: the store refuses writes until the app restarts. */
  problem: string | null = null;
  private secrets: Record<string, string> = {};
  private readonly undos = new Map<string, { at: number; before: Automation | null; after: string | null; secret?: string }>();
  private writing: Promise<unknown> = Promise.resolve();

  constructor(private readonly files: JsonFiles, private readonly box: SecretBox = plainBox) {}

  /** The file `load` was reading when it failed, and whether its copy is already aside. */
  private reading = "";
  private asideFor: string | null = null;

  async load(): Promise<void> {
    this.problem = null;
    const files = this.files;
    const reader: JsonFiles = { ...files, readJson: (file, fallback) => { this.reading = file; return files.readJson(file, fallback); } };
    try {
      const saved = await reader.readJson<{ version?: number; automations?: Automation[]; settings?: Partial<AutomationSettings>; missed?: number }>("automations.json", {});
      if (saved.version !== undefined && saved.version > STORE_VERSION) throw new Error("Automations were saved by a newer version of the app.");
      this.automations = Array.isArray(saved.automations) ? saved.automations : [];
      // A webhook saved with the one-field filter of earlier builds keeps it as a list of one.
      for (const automation of this.automations) {
        const hook = automation.webhook as (WebhookSettings & { payloadFilter?: PayloadFilter }) | undefined;
        if (hook?.payloadFilter) { hook.payloadFilters = [hook.payloadFilter]; delete hook.payloadFilter; }
      }
      this.settings = { ...DEFAULT_SETTINGS, ...saved.settings };
      this.missed = typeof saved.missed === "number" ? saved.missed : 0;
      this.runs = (await reader.readJson<{ runs?: AutomationRun[] }>("runs.json", {})).runs ?? [];
      const calls = await reader.readJson<{ calls?: WebhookCall[]; deliveries?: string[]; eventIds?: { id: string; at: number }[] }>("calls.json", {});
      this.eventIds = calls.eventIds ?? [];
      this.calls = calls.calls ?? [];
      this.deliveries = calls.deliveries ?? [];
      this.waits = (await reader.readJson<{ waits?: Wait[] }>("waits.json", {})).waits ?? [];
      this.secrets = (await reader.readJson<{ secrets?: Record<string, string> }>("secrets.json", {})).secrets ?? {};
      this.appEvents = (await reader.readJson<{ events?: AppEventRecord[] }>("events.json", {})).events ?? [];
      this.goals = (await reader.readJson<{ goals?: GoalRun[] }>("goals.json", {})).goals ?? [];
      this.reclaim = (await reader.readJson<{ report?: ReclaimReport | null }>("reclaim.json", {})).report ?? null;
      for (const automation of this.automations) automation.durationMinutes ??= 30;
    } catch (error) {
      this.problem = `Automations could not be read: ${(error as Error).message}`;
      // The unreadable file is copied aside once, so a repair (or a person) can still read it.
      if (this.asideFor !== this.reading && this.files.copyAside) {
        this.asideFor = this.reading;
        const copy = await this.files.copyAside(this.reading).catch(() => null);
        if (copy) this.problem = `${this.problem} A copy is kept as ${copy}.`;
      }
    }
  }

  /** One write at a time, each finished before the next. */
  private queue<T>(action: () => Promise<T>): Promise<T> {
    const result = this.writing.then(() => {
      if (this.problem) throw new Error(this.problem);
      return action();
    });
    this.writing = result.catch(() => {});
    return result;
  }
  saveAutomations(): Promise<void> {
    return this.queue(() => this.files.writeJson("automations.json", { version: STORE_VERSION, automations: this.automations, settings: this.settings, missed: this.missed }));
  }
  saveRuns(): Promise<void> {
    const kept: AutomationRun[] = [];
    const counts = new Map<string, number>();
    for (const run of [...this.runs].reverse()) {
      const count = counts.get(run.automationId) ?? 0;
      if (count >= RUNS_PER_AUTOMATION || kept.length >= MAX_RUNS) continue;
      counts.set(run.automationId, count + 1);
      kept.push(run);
    }
    this.runs = kept.reverse();
    return this.queue(() => this.files.writeJson("runs.json", { runs: this.runs }));
  }
  saveCalls(): Promise<void> {
    const counts = new Map<string, number>();
    this.calls = [...this.calls].reverse().filter((call) => {
      const count = counts.get(call.automationId) ?? 0;
      counts.set(call.automationId, count + 1);
      return count < CALLS_PER_WEBHOOK;
    }).reverse();
    this.deliveries = this.deliveries.slice(-500);
    return this.queue(() => this.files.writeJson("calls.json", { calls: this.calls, deliveries: this.deliveries, eventIds: this.eventIds }));
  }
  saveWaits(): Promise<void> {
    return this.queue(() => this.files.writeJson("waits.json", { waits: this.waits }));
  }
  saveEvents(): Promise<void> {
    const counts = new Map<string, number>();
    this.appEvents = [...this.appEvents].reverse().filter((event) => {
      const count = counts.get(event.automationId) ?? 0;
      counts.set(event.automationId, count + 1);
      return count < EVENTS_PER_AUTOMATION;
    }).reverse();
    return this.queue(() => this.files.writeJson("events.json", { events: this.appEvents }));
  }
  saveGoals(): Promise<void> {
    if (this.goalsTimer) { clearTimeout(this.goalsTimer); this.goalsTimer = null; }
    this.goalsWrittenAt = Date.now();
    this.goals = this.goals.slice(-MAX_GOALS);
    return this.queue(() => this.files.writeJson("goals.json", { goals: this.goals }));
  }
  /**
   * GP-20: a progress note (goal_progress, said every turn) writes goals.json at most once per
   * PROGRESS_WRITE_MS; the last note always lands, and any full save in between takes it along.
   */
  saveGoalsSoon(): void {
    if (this.goalsTimer) return;
    const wait = Math.max(0, this.goalsWrittenAt + PROGRESS_WRITE_MS - Date.now());
    this.goalsTimer = setTimeout(() => { this.goalsTimer = null; void this.saveGoals().catch(() => {}); }, wait);
    this.goalsTimer.unref?.();
  }
  private goalsTimer: ReturnType<typeof setTimeout> | null = null;
  private goalsWrittenAt = 0;
  saveReclaim(): Promise<void> {
    return this.queue(() => this.files.writeJson("reclaim.json", { report: this.reclaim }));
  }
  private saveSecrets(): Promise<void> {
    return this.queue(() => this.files.writeJson("secrets.json", { secrets: this.secrets }));
  }

  get(id: unknown): Automation {
    const automation = this.automations.find((entry) => entry.id === id);
    if (!automation) throw new Error("This automation no longer exists.");
    return automation;
  }

  /** GP-20: the one secret a loopback POST to /events/<name> carries; made on first use. */
  async eventsSecret(): Promise<string> {
    if (!this.secrets.__events) { this.secrets.__events = this.box.seal(randomBytes(24).toString("hex")); await this.saveSecrets(); }
    return this.box.open(this.secrets.__events);
  }
  secret(id: string): string {
    const sealed = this.secrets[id];
    if (!sealed) throw new Error("This automation has no webhook secret.");
    return this.box.open(sealed);
  }
  async rotateSecret(id: string): Promise<string> {
    const automation = this.get(id);
    if (automation.kind !== "webhook" || !automation.webhook) throw new Error("Only a webhook has a secret.");
    const secret = randomBytes(24).toString("base64url");
    this.secrets[id] = this.box.seal(secret);
    automation.webhook.token = randomBytes(16).toString("hex");
    automation.updatedAt = Date.now();
    await this.saveSecrets();
    await this.saveAutomations();
    return secret;
  }

  /** Checks an editor or tool draft against the roster and the current automation, if any. */
  checkedDraft(draft: AutomationDraft, roster: CrewRoster, now: number, current?: Automation): Omit<Automation, "id" | "createdAt" | "updatedAt" | "createdBy" | "failures" | "checkedAt"> {
    if (!draft || typeof draft !== "object") throw new Error("Describe the automation.");
    const kind = draft.kind ?? current?.kind ?? "schedule";
    if (!["schedule", "webhook", "app", "arrival", "event"].includes(kind)) throw new Error("Choose a schedule, a webhook, an app event, an event or your arrival.");
    if (current && kind !== current.kind) throw new Error("An automation keeps its kind. Create a new one instead.");
    const chat = draft.chat ?? current?.chat;
    if (!chat || (chat.kind !== "bot" && chat.kind !== "channel")) throw new Error("Choose the bot or channel that runs it.");
    const exists = chat.kind === "bot" ? roster.bots.some((bot) => bot.id === chat.id) : roster.channels.some((channel) => channel.id === chat.id);
    if (!exists) throw new Error("That bot or channel no longer exists.");
    const timeZone = draft.timeZone ?? current?.timeZone ?? Intl.DateTimeFormat().resolvedOptions().timeZone;
    if (!isTimeZone(timeZone)) throw new Error(`"${String(timeZone)}" is not a time zone.`);
    const result: ReturnType<AutomationStore["checkedDraft"]> = {
      kind, chat: { kind: chat.kind, id: chat.id }, timeZone,
      name: text(draft.name ?? current?.name, 80, "Name"),
      instructions: text(draft.instructions ?? current?.instructions, 8000, "Instructions"),
      enabled: draft.enabled ?? current?.enabled ?? true,
      overlap: draft.overlap ?? current?.overlap ?? "skip",
      continuity: draft.continuity ?? current?.continuity ?? false,
      runOnStartup: draft.runOnStartup ?? current?.runOnStartup ?? false,
      timeoutMinutes: integer(draft.timeoutMinutes ?? current?.timeoutMinutes ?? 60, 1, 240, "The run limit in minutes"),
      durationMinutes: integer(draft.durationMinutes ?? current?.durationMinutes ?? 30, 5, 240, "The expected length in minutes"),
      ...(current?.attachments?.length ? { attachments: current.attachments } : {}),
      ...(current?.retryAt ? { retryAt: current.retryAt } : {}),
    };
    const goal = draft.goal === null ? undefined : draft.goal !== undefined ? checkedBudget(draft.goal, current?.goal ?? DEFAULT_GOAL_BUDGET) : current?.goal;
    if (goal) result.goal = goal;
    const computer = draft.computer === null ? undefined : draft.computer ?? current?.computer;
    if (computer !== undefined && computer !== "mac" && computer !== "sandbox") throw new Error("Choose this Mac or the sandbox.");
    if (computer) result.computer = computer;
    const deliver = draft.deliver ?? current?.deliver ?? "chat";
    if (deliver !== "chat" && deliver !== "inbox") throw new Error("Choose where the result goes.");
    if (deliver === "inbox") result.deliver = "inbox";
    const model = draft.model === null ? undefined : draft.model ?? current?.model;
    if (model !== undefined && (typeof model !== "string" || !/^[\w.:/@-]{1,120}$/.test(model))) throw new Error("Choose a model from the list.");
    if (model) result.model = model;
    const script = draft.script === null ? undefined : draft.script !== undefined ? checkedScript(draft.script, current?.script) : current?.script;
    if (script) result.script = script;
    if (typeof result.enabled !== "boolean" || typeof result.continuity !== "boolean" || typeof result.runOnStartup !== "boolean") throw new Error("Invalid switch value.");
    if (!["skip", "queue"].includes(result.overlap)) throw new Error("Choose what happens when a run is still going.");
    if (kind === "schedule") {
      const unchanged = draft.schedule === undefined && current?.schedule;
      result.schedule = unchanged ? current.schedule : checkedSchedule(draft.schedule, now);
    }
    if (kind === "event") {
      const name = draft.eventName ?? current?.eventName;
      if (typeof name !== "string" || !EVENT_NAME.test(name)) throw new Error("Name the event with letters, digits, dots, dashes or underscores, like deploy.done.");
      result.eventName = name.toLowerCase();
    }
    if (kind === "arrival") {
      const idleHours = integer(draft.arrival?.idleHours ?? current?.arrival?.idleHours ?? 4, 1, 24, "Hours away");
      result.arrival = { idleHours, ...(current?.arrival?.lastDay ? { lastDay: current.arrival.lastDay } : {}) };
    }
    if (kind === "webhook") {
      const input = draft.webhook ?? {};
      const eventTypes = input.eventTypes ?? current?.webhook?.eventTypes ?? [];
      if (!Array.isArray(eventTypes) || eventTypes.length > 20 || !eventTypes.every((type) => typeof type === "string" && /^[\w.:/-]{1,80}$/.test(type))) throw new Error("Event types are names like push or issues.opened, separated by commas.");
      const filters = input.payloadFilters === null ? [] : input.payloadFilters ?? current?.webhook?.payloadFilters ?? [];
      if (!Array.isArray(filters) || filters.length > MAX_PAYLOAD_FILTERS) throw new Error(`A payload filter has at most ${MAX_PAYLOAD_FILTERS} fields.`);
      for (const filter of filters) {
        if (!filter || typeof filter.path !== "string" || !/^[\w.-]{1,120}$/.test(filter.path) || typeof filter.equals !== "string" || filter.equals.length > 200) throw new Error("A payload filter is a dotted path like action and the text it must equal.");
      }
      result.webhook = {
        token: current?.webhook?.token ?? randomBytes(16).toString("hex"),
        eventTypes: [...new Set(eventTypes)],
        ...(filters.length ? { payloadFilters: filters.map((filter) => ({ path: filter.path, equals: filter.equals })) } : {}),
        maxPending: integer(input.maxPending ?? current?.webhook?.maxPending ?? 3, 1, 20, "Waiting runs"),
        ...(current?.webhook?.lastBody ? { lastBody: current.webhook.lastBody, lastReceivedAt: current.webhook.lastReceivedAt } : {}),
      };
    }
    if (kind === "app") {
      const input = draft.app ?? current?.app;
      if (!input) throw new Error("Choose the connector and what to watch.");
      const args = input.args ?? {};
      if (typeof args !== "object" || Array.isArray(args) || JSON.stringify(args).length > 4000) throw new Error("The tool's arguments must be a small JSON object.");
      // A-1082: the account to check; null goes back to automatic, absent keeps the saved choice.
      const choice = draft.app && "connectionId" in draft.app ? draft.app.connectionId : current?.app?.connectionId;
      const connectionId = typeof choice === "string" && choice ? text(choice, 200, "Account") : undefined;
      const label = draft.app?.accountLabel ?? (connectionId === current?.app?.connectionId ? current?.app?.accountLabel : undefined);
      const same = current?.app && current.app.connectorId === input.connectorId && current.app.tool === input.tool && JSON.stringify(current.app.args) === JSON.stringify(args)
        && current.app.connectionId === connectionId;
      result.app = {
        connectorId: text(input.connectorId, 63, "Connector"), connectorName: ("connectorName" in input && typeof input.connectorName === "string" ? input.connectorName : current?.app?.connectorName) ?? input.connectorId,
        tool: text(input.tool, 64, "Tool"), args,
        everyMinutes: integer(input.everyMinutes ?? current?.app?.everyMinutes ?? 15, 15, 1440, "Minutes between checks"),
        ...(connectionId ? { connectionId, ...(typeof label === "string" && label ? { accountLabel: label.slice(0, 120) } : {}) } : {}),
        ...(same && current?.app?.lastDigest ? { lastDigest: current.app.lastDigest, lastPolledAt: current.app.lastPolledAt } : {}),
      };
    }
    return result;
  }

  /** A user's save approves its script; a bot's change leaves it waiting for the user. */
  private approve(automation: Automation, by: "user" | "bot", now: number): void {
    if (!automation.script) return;
    const hash = sourceHash(automation.script.source);
    if (by === "user") automation.script.approvedHash = hash;
    if (automation.script.approvedHash === hash) {
      if (automation.needs?.reason === "approval") delete automation.needs;
    } else automation.needs = { reason: "approval", detail: "Approve its program on the Automations page before it runs.", since: now };
  }
  async approveScript(id: string, now: number): Promise<void> {
    const automation = this.get(id);
    if (!automation.script) throw new Error("This automation has no program.");
    this.approve(automation, "user", now);
    await this.saveAutomations();
  }

  async create(draft: AutomationDraft, roster: CrewRoster, createdBy: "user" | "bot", now: number): Promise<{ automation: Automation; secret?: string; undo: string }> {
    if (this.automations.length >= MAX_AUTOMATIONS) throw new Error(`There are already ${MAX_AUTOMATIONS} automations. Delete one first.`);
    const automation: Automation = { id: randomUUID(), ...this.checkedDraft(draft, roster, now), createdAt: now, updatedAt: now, createdBy, failures: 0, checkedAt: now };
    this.approve(automation, createdBy, now);
    this.automations.push(automation);
    let secret: string | undefined;
    if (automation.kind === "webhook") {
      secret = randomBytes(24).toString("base64url");
      this.secrets[automation.id] = this.box.seal(secret);
      await this.saveSecrets();
    }
    await this.saveAutomations();
    return { automation, ...(secret ? { secret } : {}), undo: this.remember(null, automation.id) };
  }

  async update(id: string, draft: AutomationDraft, roster: CrewRoster, now: number, by: "user" | "bot" = "user"): Promise<{ automation: Automation; undo: string }> {
    const current = this.get(id);
    const before = structuredClone(current);
    const checked = this.checkedDraft(draft, roster, now, current);
    const next: Automation = { ...current, ...checked, updatedAt: now };
    if (!checked.model) delete next.model;
    if (!checked.deliver) delete next.deliver;
    if (!checked.computer) delete next.computer;
    // A changed schedule starts counting from now, so old times are not reported as missed.
    if (JSON.stringify(next.schedule) !== JSON.stringify(current.schedule) || (next.enabled && !current.enabled)) next.checkedAt = now;
    if (next.enabled && !current.enabled) { next.failures = 0; delete next.needs; delete next.retryAt; }
    if (draft.script !== undefined) this.approve(next, by, now);
    this.automations = this.automations.map((entry) => entry.id === id ? next : entry);
    await this.saveAutomations();
    return { automation: next, undo: this.remember(before, id) };
  }

  async remove(id: string): Promise<string> {
    const current = this.get(id);
    this.automations = this.automations.filter((entry) => entry.id !== id);
    const secret = this.secrets[id];
    delete this.secrets[id];
    await this.saveAutomations();
    if (secret) await this.saveSecrets();
    return this.remember(current, null, secret);
  }

  private remember(before: Automation | null, after: string | null, secret?: string): string {
    const now = Date.now();
    for (const [token, entry] of this.undos) if (now - entry.at > UNDO_MS) this.undos.delete(token);
    const token = randomBytes(9).toString("base64url");
    this.undos.set(token, { at: now, before: before && structuredClone(before), after, ...(secret ? { secret } : {}) });
    return token;
  }

  /** Puts an automation back as it was before a change: a creation is removed, a deletion restored. */
  async undo(token: unknown): Promise<Automation | null> {
    const entry = typeof token === "string" ? this.undos.get(token) : undefined;
    if (!entry || Date.now() - entry.at > UNDO_MS) throw new Error("This change can no longer be undone.");
    this.undos.delete(token as string);
    const others = this.automations.filter((automation) => automation.id !== entry.after && automation.id !== entry.before?.id);
    if (entry.before) {
      // Time that passed while it was deleted or changed is not counted as missed.
      const restored = { ...entry.before, checkedAt: Math.max(entry.before.checkedAt, Date.now()) };
      this.automations = [...others, restored];
      if (entry.secret) { this.secrets[restored.id] = entry.secret; await this.saveSecrets(); }
    } else {
      this.automations = others;
      if (entry.after && this.secrets[entry.after]) { delete this.secrets[entry.after]; await this.saveSecrets(); }
    }
    await this.saveAutomations();
    return entry.before;
  }

  /** Automations that run in this bot or channel. */
  forChat(chat: CrewChat): Automation[] {
    return this.automations.filter((automation) => automation.chat.kind === chat.kind && automation.chat.id === chat.id);
  }
}

/** Checks a program from an editor or tool. */
export function checkedScript(value: { source?: unknown; tools?: unknown; args?: unknown }, current?: ScriptSettings): ScriptSettings {
  const source = text(value.source, 20_000, "The program");
  if (!Array.isArray(value.tools) || !value.tools.every((tool) => tool === "shell" || tool === "fetch")) throw new Error("A program may use shell and fetch.");
  const args = value.args ?? current?.args ?? {};
  if (typeof args !== "object" || Array.isArray(args) || Object.keys(args).length > 20 || !Object.entries(args).every(([key, entry]) => /^\w{1,40}$/.test(key) && typeof entry === "string" && entry.length <= 2000)) throw new Error("Program arguments are up to 20 names with text values.");
  return { source, tools: [...new Set(value.tools as ScriptSettings["tools"])], args: args as Record<string, string>, ...(current?.approvedHash ? { approvedHash: current.approvedHash } : {}) };
}
