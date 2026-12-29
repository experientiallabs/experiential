/**
 * The cloud agents API's documents (`/api/cloud-agents`, docs/cloud-agents-api.md in the platform
 * repo), parsed at the boundary: every answer is checked field by field and a document that does
 * not match becomes a `CloudAgentsError` with code `unreadable_answer`, never a half-typed value.
 */

import { listingName, type ListingEntry } from "./model-listing.js";
import type { RunEvent, RunEventBody } from "../runner/protocol.js";

/** A refused or failed cloud agents call. `code` is the server's machine code when it sent one. */
export class CloudAgentsError extends Error {
  constructor(
    message: string,
    /** HTTP status, or 0 when no response arrived (offline, timeout, cancelled). */
    readonly status: number,
    readonly code?: string
  ) {
    super(message);
    this.name = "CloudAgentsError";
  }
}

export const unreadable = (what: string): CloudAgentsError =>
  new CloudAgentsError(`The cloud agents API sent an unreadable ${what}.`, 200, "unreadable_answer");

export interface CloudLimits {
  nameChars: number;
  instructionsChars: number;
  memoryChars: number;
  promptChars: number;
  steerChars: number;
  scheduleIntervalSeconds: { min: number; max: number };
}

export interface CloudCapabilities {
  enabled: boolean;
  canCreate: boolean;
  /** `key_has_no_owner`, `no_host_capacity`, `verification_required`, or a newer code; null when creating is open. */
  createBlockedReason: string | null;
  /** The organization has no verified card: show the verify step instead of the create form. */
  verificationRequired: boolean;
  pricePerMinuteCredits: number | null;
  idleStopSeconds: number | null;
  limits: CloudLimits | null;
}

/** What the scheduler did at the last due slot. */
export type CloudRunOutcome = "started" | "skipped_busy" | "skipped_offline" | "skipped_stopped" | "skipped_no_credits" | "skipped_invalid";
export type CloudRunState = "starting" | "running" | "complete" | "aborted" | "limit" | "error" | "interrupted";

export interface CloudLastRun {
  at: string;
  /** One of `CloudRunOutcome`, or a newer value shown as is. */
  outcome: string;
  runStatus: string | null;
}

interface ScheduleCommon { prompt: string; enabled: boolean; nextAt: string | null; lastRun: CloudLastRun | null }
export type CloudSchedule =
  | ({ kind: "interval"; intervalSeconds: number } & ScheduleCommon)
  | ({ kind: "cron"; cron: string; timezone: string } & ScheduleCommon);

/** A schedule as sent: exactly one of `intervalSeconds` and `cron` (with `timezone`). */
export type CloudScheduleBody =
  | { intervalSeconds: number; prompt: string; enabled: boolean }
  | { cron: string; timezone: string; prompt: string; enabled: boolean };

export interface CloudAgent {
  agentId: string;
  sessionId: string;
  ownerUserId: string;
  name: string;
  model: string;
  desired: "running" | "stopped";
  /** `starting`, `idle`, `busy`, `exited`, `crashed`, or null before the first report. */
  process: string | null;
  /** `starting`, `running`, `stopping`, `stopped`, or null. */
  container: string | null;
  hostOnline: boolean;
  keepOn: boolean;
  activeRunId: string | null;
  lastError: string | null;
  stoppedForCredits: boolean;
  /** The organization cannot pay for this agent right now (a running agent reports it too). */
  outOfCredits: boolean;
  schedule: CloudSchedule | null;
  createdAt: string;
  updatedAt: string;
  /** The agent's workspace directory: tool events name files by absolute path under it (null from an older server). */
  workspaceRoot: string | null;
  /** Single-agent reads carry the text; the list carries only `hasInstructions` / `hasMemory`. */
  instructions?: string | null;
  memory?: string | null;
  hasInstructions?: boolean;
  hasMemory?: boolean;
}

export interface CloudRun {
  runId: string;
  state: string;
  prompt: string;
  /** `schedule` for a turn the schedule started, else null. */
  source: string | null;
  model: string;
  startedAt: string;
  endedAt: string | null;
  turns: number;
  costCredits: number;
  live: boolean;
}

/**
 * One event of a turn. A kind this client does not know, or a known kind whose fields do not
 * match, arrives as `unsupported` (the caller shows a quiet row and logs it) instead of failing the turn.
 */
export type CloudRunEvent = RunEvent | { seq: number; ts: number; type: "unsupported"; kind: string };

export interface CloudHistoryTurn { run: CloudRun; events: CloudRunEvent[] }
export interface CloudHistory { turns: CloudHistoryTurn[]; hasEarlier: boolean; before: string | null }

export type CloudUsageWindow = "24h" | "7d" | "30d";
export interface CloudUsage {
  window: string;
  since: string;
  container: { seconds: number; billedMinutes: number; credits: number; segments: number; openSegments: number; pricePerMinuteCredits: number };
  /** Null when the usage store cannot be read right now. */
  tokens: { credits: number; inputTokens: number; outputTokens: number; requests: number } | null;
}

/** One entry of an agent's workspace (`GET /{agentId}/files`). `path` is relative to the workspace. */
export interface CloudFileEntry { path: string; type: "file" | "dir" | "symlink" | "other"; size: number; mtimeMs: number }
export interface CloudFileList { dir: string; recursive: boolean; entries: CloudFileEntry[]; truncated: boolean }
/** A file the machine uploaded for download (`GET /{agentId}/files/content`): `url` works for five minutes. */
export interface CloudFileContent { path: string; name: string; size: number; sha256: string; contentType: string; url: string; expiresAt: string }

const FILE_TYPES = new Set(["file", "dir", "symlink", "other"]);
export function parseFileList(value: unknown): CloudFileList {
  if (!isObject(value) || !Array.isArray(value.entries)) throw unreadable("file list");
  const entries = value.entries.map((entry) => {
    if (!isObject(entry) || !str(entry.path) || !num(entry.size) || !num(entry.mtimeMs)) throw unreadable("file list");
    const type = FILE_TYPES.has(entry.type as string) ? entry.type as CloudFileEntry["type"] : "other";
    return { path: entry.path, type, size: entry.size, mtimeMs: entry.mtimeMs };
  });
  return { dir: str(value.dir) ? value.dir : "", recursive: value.recursive === true, entries, truncated: value.truncated === true };
}
export function parseFileContent(value: unknown): CloudFileContent {
  if (!isObject(value) || !str(value.path) || !str(value.url) || !str(value.sha256) || !/^[0-9a-f]{64}$/i.test(value.sha256) || !num(value.size)) throw unreadable("file answer");
  return { path: value.path, name: str(value.name) && value.name ? value.name : value.path.split("/").pop() ?? value.path, size: value.size,
    sha256: value.sha256.toLowerCase(), contentType: str(value.contentType) ? value.contentType : "application/octet-stream", url: value.url,
    expiresAt: str(value.expiresAt) ? value.expiresAt : "" };
}

/** A model the picker offers: `/api/models` rows whose `playground_agent_allowed` is true. */
export interface CloudModel { slug: string; name: string; rank: number | null }

export interface CreateCloudAgent {
  name: string;
  model: string;
  keepOn?: boolean;
  instructions?: string;
  memory?: string;
  schedule?: CloudScheduleBody;
}

export interface UpdateCloudAgent {
  name?: string;
  desired?: "running" | "stopped";
  keepOn?: boolean;
  schedule?: CloudScheduleBody | null;
  instructions?: string | null;
  memory?: string | null;
}

type Raw = Record<string, unknown>;
const isObject = (value: unknown): value is Raw => typeof value === "object" && value !== null && !Array.isArray(value);
const str = (value: unknown): value is string => typeof value === "string";
const num = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const bool = (value: unknown): value is boolean => typeof value === "boolean";
const nullable = <T>(value: unknown, check: (value: unknown) => value is T): value is T | null => value === null || check(value);
const optional = <T>(value: unknown, check: (value: unknown) => value is T): boolean => value === undefined || check(value);

function parseLimits(value: unknown): CloudLimits | null {
  if (!isObject(value)) return null;
  const interval = value.scheduleIntervalSeconds;
  if (!num(value.nameChars) || !num(value.instructionsChars) || !num(value.memoryChars) || !num(value.promptChars) || !num(value.steerChars)
    || !isObject(interval) || !num(interval.min) || !num(interval.max)) return null;
  return { nameChars: value.nameChars, instructionsChars: value.instructionsChars, memoryChars: value.memoryChars, promptChars: value.promptChars,
    steerChars: value.steerChars, scheduleIntervalSeconds: { min: interval.min, max: interval.max } };
}

export function parseCapabilities(value: unknown): CloudCapabilities {
  if (!isObject(value) || !bool(value.enabled)) throw unreadable("capabilities answer");
  return {
    enabled: value.enabled,
    canCreate: value.canCreate === true,
    createBlockedReason: str(value.createBlockedReason) ? value.createBlockedReason : null,
    verificationRequired: value.verificationRequired === true || value.createBlockedReason === "verification_required",
    pricePerMinuteCredits: num(value.pricePerMinuteCredits) ? value.pricePerMinuteCredits : null,
    idleStopSeconds: num(value.idleStopSeconds) ? value.idleStopSeconds : null,
    limits: parseLimits(value.limits),
  };
}

function parseLastRun(value: unknown): CloudLastRun | null {
  if (value === null || value === undefined) return null;
  if (!isObject(value) || !str(value.at) || !str(value.outcome) || !nullable(value.runStatus ?? null, str)) throw unreadable("schedule");
  return { at: value.at, outcome: value.outcome, runStatus: (value.runStatus as string | null | undefined) ?? null };
}

export function parseSchedule(value: unknown): CloudSchedule | null {
  if (value === null || value === undefined) return null;
  if (!isObject(value) || !str(value.prompt) || !bool(value.enabled) || !nullable(value.nextAt ?? null, str)) throw unreadable("schedule");
  const common = { prompt: value.prompt, enabled: value.enabled, nextAt: (value.nextAt as string | null | undefined) ?? null, lastRun: parseLastRun(value.lastRun) };
  if (value.kind === "interval" && num(value.intervalSeconds)) return { kind: "interval", intervalSeconds: value.intervalSeconds, ...common };
  if (value.kind === "cron" && str(value.cron) && str(value.timezone)) return { kind: "cron", cron: value.cron, timezone: value.timezone, ...common };
  throw unreadable("schedule");
}

export function parseAgent(value: unknown): CloudAgent {
  if (!isObject(value)) throw unreadable("agent");
  const v = value;
  if (!str(v.agentId) || !str(v.sessionId) || !str(v.name) || !str(v.model) || (v.desired !== "running" && v.desired !== "stopped")
    || !nullable(v.process ?? null, str) || !nullable(v.container ?? null, str) || !bool(v.keepOn) || !nullable(v.activeRunId ?? null, str)
    || !nullable(v.lastError ?? null, str) || !str(v.createdAt) || !str(v.updatedAt)
    || !optional(v.instructions, (x): x is string | null => x === null || str(x)) || !optional(v.memory, (x): x is string | null => x === null || str(x))) {
    throw unreadable("agent");
  }
  const agent: CloudAgent = {
    agentId: v.agentId, sessionId: v.sessionId, ownerUserId: str(v.ownerUserId) ? v.ownerUserId : "", name: v.name, model: v.model, desired: v.desired,
    process: (v.process as string | null | undefined) ?? null, container: (v.container as string | null | undefined) ?? null,
    hostOnline: v.hostOnline !== false, keepOn: v.keepOn, activeRunId: (v.activeRunId as string | null | undefined) ?? null,
    lastError: (v.lastError as string | null | undefined) ?? null, stoppedForCredits: v.stoppedForCredits === true, outOfCredits: v.outOfCredits === true,
    schedule: parseSchedule(v.schedule), createdAt: v.createdAt, updatedAt: v.updatedAt,
    workspaceRoot: str(v.workspaceRoot) && v.workspaceRoot.startsWith("/") ? v.workspaceRoot.replace(/\/+$/, "") : null,
  };
  if (v.instructions !== undefined) agent.instructions = v.instructions as string | null;
  if (v.memory !== undefined) agent.memory = v.memory as string | null;
  if (bool(v.hasInstructions)) agent.hasInstructions = v.hasInstructions;
  if (bool(v.hasMemory)) agent.hasMemory = v.hasMemory;
  return agent;
}

export function parseRun(value: unknown): CloudRun {
  if (!isObject(value)) throw unreadable("run");
  const v = value;
  if (!str(v.runId) || !str(v.state) || !str(v.prompt) || !nullable(v.source ?? null, str) || !str(v.model) || !str(v.startedAt)
    || !nullable(v.endedAt ?? null, str)) throw unreadable("run");
  return {
    runId: v.runId, state: v.state, prompt: v.prompt, source: (v.source as string | null | undefined) ?? null, model: v.model, startedAt: v.startedAt,
    endedAt: (v.endedAt as string | null | undefined) ?? null, turns: num(v.turns) ? v.turns : 0, costCredits: num(v.costCredits) ? v.costCredits : 0, live: v.live === true,
  };
}

const strings = (value: unknown): value is string[] => Array.isArray(value) && value.every(str);
const RUN_END = new Set(["complete", "aborted", "limit", "error", "interrupted"]);
const TODO = new Set(["pending", "in_progress", "completed"]);

/** Whether `v` carries the fields its `type` needs (extra fields are ignored, as the contract asks). */
function bodyValid(v: Raw): boolean {
  switch (v.type) {
    case "run_start": return str(v.runId) && str(v.model) && str(v.prompt) && optional(v.attachments, strings) && optional(v.restored, bool);
    case "user_message": return str(v.text);
    case "text": case "thinking": return str(v.delta) && optional(v.endTs, num);
    case "tool_start": return str(v.id) && str(v.name) && isObject(v.args);
    case "tool_update": return str(v.id) && str(v.output);
    case "tool_end": return str(v.id) && str(v.name) && bool(v.isError) && str(v.output) && num(v.durationMs) && optional(v.media, Array.isArray);
    case "todo": return Array.isArray(v.items) && v.items.every((item) => isObject(item) && str(item.content) && TODO.has(item.status as string));
    case "question": return str(v.id) && str(v.question) && strings(v.options);
    case "turn": return str(v.model) && num(v.inputTokens) && num(v.cachedInputTokens) && num(v.outputTokens) && nullable(v.costUsd ?? null, num)
      && num(v.durationMs) && str(v.stopReason);
    case "files": return Array.isArray(v.files) && v.files.every((file) => isObject(file) && str(file.path) && num(file.size));
    case "error": return str(v.message) && optional(v.code, str);
    case "run_end": return RUN_END.has(v.status as string) && num(v.turns) && num(v.durationMs);
    default: return false;
  }
}

/**
 * One run event from JSON, or null when it is not an event at all (no numeric `seq`/`ts`, no
 * string `type`). Known kinds are checked field by field; anything else becomes `unsupported`.
 */
export function parseRunEvent(value: unknown): CloudRunEvent | null {
  if (!isObject(value) || !num(value.seq) || !num(value.ts) || !str(value.type)) return null;
  if (!bodyValid(value)) return { seq: value.seq, ts: value.ts, type: "unsupported", kind: value.type };
  const event = { ...value } as unknown as RunEvent & { attachments?: string[]; restored?: boolean; costUsd?: number | null };
  if (event.type === "run_start") { event.attachments ??= []; event.restored ??= false; }
  // A cloud turn's charge is not known to the agent (costUsd is null); spend is read from /usage.
  if (event.type === "turn") event.costUsd = (value.costUsd as number | null | undefined) ?? null;
  if (event.type === "run_end") event.costUsd = num(value.costUsd) ? value.costUsd : 0;
  return event as CloudRunEvent;
}

export function parseHistory(value: unknown): CloudHistory {
  if (!isObject(value) || !Array.isArray(value.turns)) throw unreadable("history");
  const turns = value.turns.map((entry) => {
    if (!isObject(entry) || !Array.isArray(entry.events)) throw unreadable("history");
    const events = entry.events.map(parseRunEvent).filter((event): event is CloudRunEvent => event !== null);
    return { run: parseRun(entry.run), events };
  });
  return { turns, hasEarlier: value.hasEarlier === true, before: str(value.before) ? value.before : null };
}

export function parseUsage(value: unknown): CloudUsage {
  if (!isObject(value) || !isObject(value.container)) throw unreadable("usage answer");
  const c = value.container;
  if (!num(c.seconds) || !num(c.billedMinutes) || !num(c.credits)) throw unreadable("usage answer");
  const t = value.tokens;
  const tokens = isObject(t) && num(t.credits)
    ? { credits: t.credits, inputTokens: num(t.inputTokens) ? t.inputTokens : 0, outputTokens: num(t.outputTokens) ? t.outputTokens : 0, requests: num(t.requests) ? t.requests : 0 }
    : null;
  return {
    window: str(value.window) ? value.window : "", since: str(value.since) ? value.since : "",
    container: { seconds: c.seconds, billedMinutes: c.billedMinutes, credits: c.credits, segments: num(c.segments) ? c.segments : 0,
      openSegments: num(c.openSegments) ? c.openSegments : 0, pricePerMinuteCredits: num(c.pricePerMinuteCredits) ? c.pricePerMinuteCredits : 0 },
    tokens,
  };
}

/**
 * The models an agent may run on, from the catalog rows (`readModelListing`): admitted for agents
 * (`model.playground_agent_allowed`), and a chat model that calls tools (speech, transcription and
 * embedding rows are admitted too but cannot drive an agent). Named by the catalog's display name.
 */
export function agentModels(entries: Iterable<ListingEntry<unknown>>): CloudModel[] {
  const out: CloudModel[] = [];
  for (const { model } of entries) {
    const reads = model.input_modalities ?? ["text"];
    const writes = model.output_modalities ?? ["text"];
    if (model.playground_agent_allowed !== true || model.supported_params?.tools !== true || !reads.includes("text") || !writes.includes("text")) continue;
    out.push({ slug: model.slug, name: listingName({ model, providers: [] }) ?? model.slug, rank: num(model.preferred_rank) ? model.preferred_rank : null });
  }
  return out;
}

/** The model a new agent starts on: the catalog's best-ranked eligible model, else the first. */
export function recommendedModel(models: readonly CloudModel[]): CloudModel | undefined {
  const ranked = models.filter((model) => model.rank !== null).sort((a, b) => (a.rank ?? 0) - (b.rank ?? 0));
  return ranked[0] ?? models[0];
}

export type { RunEvent, RunEventBody };
