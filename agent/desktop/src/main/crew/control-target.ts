import { crewAgentName, type CrewBot, type CrewChannel, type CrewChat, type CrewRoster } from "../../shared.js";
import type { CrewFeatureContext } from "../crew-features/types.js";
import type { RosterBackups } from "./backups.js";
import { ControlError, type ControlCaller, type MethodAccess } from "./control.js";
import type { EventFeed } from "./control-events.js";
import type { ControlTokenStore, PairingClient } from "./pairing.js";
import type { RunWatcher } from "./runs.js";
import type { ExportTarget, ImportPlan } from "./share-build.js";
import type { InstallOutcome } from "./share-service.js";

/** What the control API needs from the sharing feature and the app. */
export interface ControlDeps {
  ctx: CrewFeatureContext;
  runs: RunWatcher;
  tokens: ControlTokenStore;
  events: EventFeed;
  backups: RosterBackups;
  /** True for `exp-code crew serve`: no window, so nobody can answer a pairing request. */
  headless: boolean;
  /**
   * Asks the user in the app window to let a client (or a bot, for one run) in. False when they
   * deny it or there is no window.
   */
  askPairing(client: PairingClient, bot?: { name: string }, signal?: AbortSignal): Promise<boolean>;
  /** Ends a headless host. Absent with a window: the user quits the app. */
  quit?(): void;
  exportFile(target: ExportTarget): Promise<{ markdown: string; fileName: string; removedSecrets: number }>;
  applyFile(markdown: string, options: { dryRun: boolean; enableSkills: boolean; prune?: boolean }): Promise<{ plan: ImportPlan; result?: InstallOutcome["result"] & { removed?: string[] } }>;
  transcript(chat: CrewChat): Promise<{ markdown: string; fileName: string }>;
}

export interface ControlMethod {
  access: MethodAccess;
  run(params: Record<string, unknown>, signal: AbortSignal, caller: ControlCaller): Promise<unknown>;
}
export type ControlMethods = Record<string, ControlMethod>;

export const MAX_CONTROL_TEXT = 100_000;
export const MAX_WAIT_MS = 60 * 60 * 1000;
export const DEFAULT_WAIT_MS = 10 * 60 * 1000;
/** Most targets one fleet request may name. */
export const MAX_TARGETS = 100;

export type Record_ = { kind: "bot"; bot: CrewBot } | { kind: "channel"; channel: CrewChannel };

/**
 * A bot or channel named by id, name or agent name (`nova`), case-insensitively. `kind` narrows the
 * search; a name that matches both a bot and a channel must say which.
 */
export function resolveTarget(roster: CrewRoster, target: unknown, kind?: unknown): Record_ {
  if (typeof target !== "string" || !target.trim() || target.length > 200) throw new ControlError("invalid", "Name a bot or a channel.");
  if (kind !== undefined && kind !== "bot" && kind !== "channel") throw new ControlError("invalid", "The kind is bot or channel.");
  const wanted = target.trim().replace(/^#/, "");
  const lower = wanted.toLowerCase();
  const slug = crewAgentName({ name: wanted });
  const matches = <T extends { id: string; name: string }>(records: T[]) => records.filter((record) => record.id === wanted)
    .concat(records.filter((record) => record.id !== wanted && record.name.toLowerCase() === lower))
    .concat(records.filter((record) => record.id !== wanted && record.name.toLowerCase() !== lower && crewAgentName(record) === slug));
  const bots = kind === "channel" ? [] : matches(roster.bots);
  const channels = kind === "bot" ? [] : matches(roster.channels);
  if (bots.length && channels.length) throw new ControlError("invalid", `"${wanted}" names a bot and a channel. Add --bot or --channel.`);
  if (bots[0]) return { kind: "bot", bot: bots[0] };
  if (channels[0]) return { kind: "channel", channel: channels[0] };
  const noun = kind === "bot" ? "bot" : kind === "channel" ? "channel" : "bot or channel";
  throw new ControlError("not_found", `No ${noun} is named "${wanted}". Run exp-code crew list to see them.`);
}

/** Several targets: a list of names, or every record of the kind with `all`. */
export function resolveTargets(roster: CrewRoster, params: Record<string, unknown>, kind: "bot" | "channel" | undefined): Record_[] {
  // GP-41: a team is a channel; for bots it means its lead and members, for channels the channel itself.
  if (params.team !== undefined) {
    if (params.all === true || (Array.isArray(params.targets) && params.targets.length)) throw new ControlError("invalid", "Name a team, targets or all, not more than one.");
    const { channel } = resolveTarget(roster, params.team, "channel") as { channel: CrewChannel };
    if (kind === "channel") return [{ kind: "channel", channel }];
    return [channel.leadId, ...channel.memberIds].flatMap((id) => roster.bots.filter((bot) => bot.id === id)).map((bot) => ({ kind: "bot" as const, bot }));
  }
  if (params.all === true) {
    if (params.targets !== undefined && !(Array.isArray(params.targets) && params.targets.length === 0)) throw new ControlError("invalid", "Name targets or say all, not both.");
    return [...(kind === "channel" ? [] : roster.bots.map((bot) => ({ kind: "bot" as const, bot }))), ...(kind === "bot" ? [] : roster.channels.map((channel) => ({ kind: "channel" as const, channel })))];
  }
  if (!Array.isArray(params.targets) || !params.targets.length) throw new ControlError("invalid", "Name at least one bot or channel.");
  if (params.targets.length > MAX_TARGETS) throw new ControlError("invalid", `Name at most ${MAX_TARGETS} at once.`);
  const seen = new Set<string>();
  return params.targets.map((target) => resolveTarget(roster, target, kind)).filter((record) => {
    const id = idOf(record);
    if (seen.has(id)) return false;
    seen.add(id);
    return true;
  });
}

export const chatOf = (record: Record_): CrewChat => record.kind === "bot" ? { kind: "bot", id: record.bot.id } : { kind: "channel", id: record.channel.id };
export const conversationOf = (record: Record_) => record.kind === "bot" ? record.bot.conversationId : record.channel.conversationId;
export const idOf = (record: Record_) => record.kind === "bot" ? record.bot.id : record.channel.id;
export const describe = (record: Record_) => record.kind === "bot" ? { kind: "bot" as const, id: record.bot.id, name: record.bot.name } : { kind: "channel" as const, id: record.channel.id, name: record.channel.name };
export const recordOf = (record: Record_) => record.kind === "bot" ? record.bot : record.channel;

export function number(value: unknown, fallback: number, max: number, label: string): number {
  if (value === undefined || value === null) return fallback;
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) throw new ControlError("invalid", `${label} must be a positive number.`);
  return Math.min(Math.floor(value), max);
}
export function flag(value: unknown, label: string): boolean {
  if (value === undefined) return false;
  if (typeof value !== "boolean") throw new ControlError("invalid", `${label} must be true or false.`);
  return value;
}
export function optionalText(value: unknown, label: string, max: number): string | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== "string") throw new ControlError("invalid", `${label} must be text.`);
  if (value.length > max) throw new ControlError("invalid", `${label} is at most ${max.toLocaleString("en-US")} characters.`);
  return value;
}

/** A roster or store error as the control socket reports it. */
export function asControlError(error: unknown): ControlError {
  if (error instanceof ControlError) return error;
  const message = (error as Error).message ?? "The request failed.";
  if (/already working|still stopping/i.test(message)) return new ControlError("busy", message);
  if (/no longer exists|unknown conversation/i.test(message)) return new ControlError("not_found", message);
  if (/sign in|signing in/i.test(message)) return new ControlError("unavailable", message);
  if (/is paused/i.test(message)) return new ControlError("forbidden", message);
  if (/choose|already uses|at most|at least|must|leads|unavailable\. refresh|invalid/i.test(message)) return new ControlError("invalid", message);
  return new ControlError("failed", message);
}
