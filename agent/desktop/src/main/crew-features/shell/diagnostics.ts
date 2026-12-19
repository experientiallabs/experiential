import { homedir } from "node:os";
import type { CrewRoster } from "../../../shared.js";
import type { RunRecord } from "./ledger.js";
import type { ShellSettings } from "./settings.js";
import { scrubSecrets } from "../../../../../src/runner/secret-scrub.js";

export type LogLevel = "info" | "warn" | "error";
export interface LogEntry { at: number; level: LogLevel; source: string; message: string }
export const MAX_LOG = 500;

/** Key-shaped text that must never leave the computer in a diagnostics file. */
const KEYS = [/xpl_[A-Za-z0-9_-]{8,}/g, /sk-[A-Za-z0-9_-]{12,}/g, /gh[pousr]_[A-Za-z0-9]{20,}/g, /xox[abprs]-[A-Za-z0-9-]{10,}/g, /Bearer\s+[A-Za-z0-9._~+/-]{12,}/gi];

/** Strips key-shaped text and the home folder's path from a log line. */
export function scrub(text: string, home = homedir()): string {
  let result = scrubSecrets(text).text;
  for (const pattern of KEYS) result = result.replace(pattern, "[key]");
  if (home.length > 1) result = result.split(home).join("~");
  return result.replace(/[\p{Cc}\p{Cf}]/gu, " ").slice(0, 2000);
}

/** The app's recent events, newest last: errors, notices, pauses and caps. Never message text. */
export class ShellLog {
  private entries: LogEntry[] = [];
  constructor(private readonly changed: () => void = () => {}) {}
  load(value: unknown): void {
    this.entries = Array.isArray(value) ? value.filter((entry): entry is LogEntry => !!entry && typeof entry.message === "string" && typeof entry.at === "number").slice(-MAX_LOG) : [];
  }
  add(level: LogLevel, source: string, message: string): void {
    this.entries.push({ at: Date.now(), level, source: scrub(source).slice(0, 60), message: scrub(message) });
    if (this.entries.length > MAX_LOG) this.entries.splice(0, this.entries.length - MAX_LOG);
    this.changed();
  }
  list(): LogEntry[] { return [...this.entries]; }
  clear(): void { this.entries = []; this.changed(); }
}

export interface DiagnosticsInput {
  app: { version: string; electron: string; chrome: string; node: string; platform: string; locale: string };
  settings: ShellSettings;
  roster: CrewRoster;
  runs: RunRecord[];
  slots: { active: number; queued: number; limit: number };
  held: number;
  secrets: number;
  log: LogEntry[];
  power: { keepingAwake: boolean; onBattery: boolean };
}

/**
 * A bug-report bundle: versions, settings, the roster's shape, recent runs and the log. It holds no
 * message text, personalities, instructions, file contents, secret names or values, or the person's name.
 */
export function diagnosticsBundle(input: DiagnosticsInput, at = Date.now()): Record<string, unknown> {
  const { userName: _name, ...settings } = input.settings;
  return {
    format: "exp-code-crew-diagnostics/1",
    createdAt: new Date(at).toISOString(),
    app: input.app,
    settings: { ...settings, userNameSet: input.settings.userName.length > 0 },
    roster: {
      bots: input.roster.bots.map((bot) => ({ id: bot.id, model: bot.model, pinned: bot.pinned, hidden: bot.hidden, unread: bot.unread, features: Object.keys(bot.extensions).sort() })),
      channels: input.roster.channels.map((channel) => ({ id: channel.id, lead: channel.leadId, members: channel.memberIds.length, responder: channel.responder, folder: channel.folder.kind, features: Object.keys(channel.extensions).sort() })),
    },
    slots: input.slots,
    held: input.held,
    secrets: input.secrets,
    power: input.power,
    runs: input.runs.slice(0, 200).map((run) => ({ runId: run.runId, kind: run.chat.kind, bot: run.botId, startedAt: new Date(run.startedAt).toISOString(),
      seconds: run.endedAt ? Math.round((run.endedAt - run.startedAt) / 1000) : null, status: run.status ?? "running", credits: run.credits, responses: run.turns, models: run.models })),
    // Scrubbed again on the way out: entries saved by an older version used a narrower list.
    log: input.log.map((entry) => ({ ...entry, source: scrub(entry.source).slice(0, 60), message: scrub(entry.message), at: new Date(entry.at).toISOString() })),
  };
}
