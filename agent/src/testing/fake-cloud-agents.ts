/**
 * An in-memory cloud agents API on loopback (the platform's `/api/cloud-agents` plus `/api/models`,
 * docs/cloud-agents-api.md), for the cloud agents client tests and the desktop e2e, which drives it
 * by direct method calls.
 *
 * Agents keep their state in memory; a run plays a script of RunEvent bodies (the fake assigns
 * `seq` from 1 and `ts`) over SSE with resume (`?after=` wins over `Last-Event-ID`). A script step
 * may also wait, hold until `release`, or close every open stream of the run without `run_end`
 * (the edge's ~100 s bound). Every request is recorded; `failNext` makes one request fail.
 * The Files routes read a per-agent in-memory workspace (fake-cloud-agents-files.ts) and, like a
 * run, wake a stopped container first (recorded in `wakes`).
 */

import { randomUUID } from "node:crypto";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import type { RunEndStatus, RunEvent, RunEventBody } from "../runner/protocol.js";
import { nextCronSlot, nextIntervalSlot, parseCron, validTimezone } from "./fake-cloud-agents-cron.js";
import { createFakeWorkspace, validateFilePaths } from "./fake-cloud-agents-files.js";
import { catalogPage, catalogRow, type CatalogModelFields } from "./fake-catalog.js";

export { FAKE_FILE_MAX_BYTES, FAKE_FILE_LIST_LIMIT, guessContentType } from "./fake-cloud-agents-files.js";

export interface CloudAgentsRequest {
  method: string;
  path: string;
  query: Record<string, string>;
  authorization: string | undefined;
  /** The parsed JSON body, the raw text when it is not JSON, or undefined when empty. */
  body: unknown;
}

/** The model fields a test names; `/api/models` answers them as production-shaped, paged rows (fake-catalog.ts). */
export type FakeModelRow = CatalogModelFields;

/** An event to emit: a known RunEvent body, or any `{type}` object (an unknown kind, a malformed one). */
export type FakeEventBody = RunEventBody | ({ type: string } & Record<string, unknown>);
export type FakeRunStep =
  | FakeEventBody
  | { wait: number }
  | { waitFor: Promise<unknown> }
  | { hold: true }
  | { closeStream: true };

export interface FakeUsage {
  container: { seconds: number; billedMinutes: number; credits: number; segments: number; openSegments: number; pricePerMinuteCredits: number };
  tokens: { credits: number; inputTokens: number; outputTokens: number; requests: number } | null;
}

export interface FakeCapabilities {
  enabled: boolean;
  /** `key_has_no_owner` also empties the list and 404s every agent route, as the contract says. */
  createBlockedReason: string | null;
  pricePerMinuteCredits: number;
  idleStopSeconds: number;
}

export interface FakeCloudAgentsOptions {
  enabled?: boolean;
  /** 404 makes `/capabilities` itself answer 404 (an older server). */
  capabilitiesStatus?: 200 | 404;
  createBlockedReason?: string | null;
  models?: FakeModelRow[];
  /** How long a stopped container takes to start (default 300). */
  wakeMs?: number;
  /** How long after Keep on the platform begins starting a stopped container (default 3000; production takes up to a minute). */
  keepOnStartMs?: number;
  /** Heartbeat comment interval on open streams (default 15000). */
  pingMs?: number;
  /** Pause between the default script's events (default 10). */
  stepMs?: number;
  /** Whether the key's member is an organization admin (`?scope=org`; default false). */
  orgAdmin?: boolean;
  /** The largest file `/files/content` uploads (default 25 MiB). */
  fileMaxBytes?: number;
}

/** A container start: by a run (a message or a scheduled turn) or by a file request. */
export interface FakeWake { agentId: string; reason: "run" | "files"; at: number }

export interface FakeLastRun { at: string; outcome: string; runStatus: string | null }

/** Fields `setAgentState` may force. */
export interface FakeAgentState {
  name: string; model: string; desired: "running" | "stopped"; process: string | null; container: string | null; hostOnline: boolean;
  keepOn: boolean; lastError: string | null; stoppedForCredits: boolean;
  /** The organization cannot pay for this agent right now (reported while running too). */
  outOfCredits: boolean;
}

export interface FakeCloudAgents {
  /** `http://127.0.0.1:<port>`. */
  origin: string;
  requests: CloudAgentsRequest[];
  /** Requests with this method and path, in order. */
  calls(method: string, path: string): CloudAgentsRequest[];
  /** Every agent as a single read shows it (with instructions and memory), newest first. */
  agents(): Record<string, unknown>[];
  /** One agent's runs, oldest first, with their recorded events. */
  runs(agentId: string): { run: Record<string, unknown>; events: RunEvent[] }[];
  /** `verificationRequired: true` is `createBlockedReason: "verification_required"` (false clears that reason). */
  setCapabilities(partial: Partial<FakeCapabilities> & { status?: 200 | 404; verificationRequired?: boolean }): void;
  setModels(rows: FakeModelRow[]): void;
  setAgentState(agentId: string, partial: Partial<FakeAgentState>): void;
  setUsage(agentId: string, usage: Partial<FakeUsage>): void;
  setLastRun(agentId: string, lastRun: FakeLastRun | null): void;
  /** Queues the script of the agent's next run (`"*"`: any agent's next run without its own). */
  scriptNextRun(agentId: string, steps: FakeRunStep[]): void;
  /** The agent's next run plays run_start, an `error` event when a code or message is given, then run_end with `status`. */
  forceRunStatus(agentId: string, status: RunEndStatus, code?: string, message?: string): void;
  /**
   * The next request matching method and path (a string with `*` for one segment, or a RegExp) answers `status` + `body` once.
   * Status 0 drops the connection without an answer instead (the caller sees the host as unreachable).
   */
  failNext(method: string, pathPattern: string | RegExp, status: number, body?: unknown): void;
  /** Lets every `{hold: true}` step of the agent's live run continue. */
  release(agentId: string): void;
  /** Fires the agent's schedule now: starts a run with source `schedule`, or records why it skipped. Returns the run id. */
  fireSchedule(agentId: string): string | null;
  /** Every container start, in order. */
  wakes: FakeWake[];
  /** Replaces the agent's workspace: relative `/`-separated paths, directories implied; a key ending in "/" is an empty directory. */
  setFiles(agentId: string, files: Record<string, string | Uint8Array>, mtimeMs?: number): void;
  /** Reports `bytes` as the file's size without allocating them (over `fileMaxBytes` is 413 too_large). */
  setFileSize(agentId: string, path: string, bytes: number): void;
  /** These paths and everything below them resolve outside the workspace: 400 outside_workspace. */
  setOutsideWorkspace(agentId: string, paths: string[]): void;
  /** The next storage download of one of the agent's files serves different bytes (a checksum mismatch). */
  corruptNextDownload(agentId: string): void;
  /** Every download link handed out so far answers 403 (past its `expiresAt`). */
  expireLinks(): void;
  close(): Promise<void>;
}

export const FAKE_OWNER_USER_ID = "user-1";

export const DEFAULT_FAKE_MODELS: FakeModelRow[] = [
  { slug: "claude-fable-5.1", display_name: "Claude Fable 5.1", playground_agent_allowed: true, preferred_rank: 1 },
  { slug: "gpt-5.5", display_name: "GPT-5.5", playground_agent_allowed: true, preferred_rank: 2 },
  { slug: "tiny-1", display_name: "Tiny 1", playground_agent_allowed: false, preferred_rank: null },
];

const DEFAULT_USAGE: FakeUsage = {
  container: { seconds: 7210, billedMinutes: 124, credits: 0, segments: 9, openSegments: 1, pricePerMinuteCredits: 0 },
  tokens: { credits: 312.4, inputTokens: 1_840_022, outputTokens: 41_200, requests: 388 },
};

const LIMITS = {
  nameChars: 80, instructionsChars: 20_000, memoryChars: 100_000, promptChars: 60_000, steerChars: 20_000,
  scheduleIntervalSeconds: { min: 60, max: 604_800 },
};
const WINDOW_MS: Record<string, number> = { "24h": 86_400_000, "7d": 7 * 86_400_000, "30d": 30 * 86_400_000 };

type StoredSchedule = ({ intervalSeconds: number } | { cron: string; timezone: string }) & { prompt: string; enabled: boolean; anchorMs: number };

interface FakeRun {
  runId: string; agentId: string; prompt: string; source: string | null; model: string; startedAt: number; endedAt: number | null;
  state: string; turns: number; events: RunEvent[]; streams: Set<ServerResponse>; abort: AbortController; holds: (() => void)[];
}

interface FakeAgent extends FakeAgentState {
  agentId: string; sessionId: string; activeRunId: string | null; schedule: StoredSchedule | null;
  lastRun: (FakeLastRun & { runId?: string }) | null; createdAt: number; updatedAt: number;
  instructions: string | null; memory: string | null; runs: FakeRun[]; usage: FakeUsage; scripts: FakeRunStep[][];
}

class Refusal { constructor(readonly status: number, readonly body: unknown) {} }
const refuse = (status: number, code: string | undefined, error: string): Refusal => new Refusal(status, code === undefined ? { error } : { error, code });
const invalid = (code: string, error: string) => refuse(422, code, error);
const iso = (ms: number) => new Date(ms).toISOString();
const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
type ControlStep = Exclude<FakeRunStep, FakeEventBody>;
const isEvent = (step: FakeRunStep | ControlStep): step is FakeEventBody => "type" in step && typeof step.type === "string";

function only(body: unknown, allowed: string[]): Record<string, unknown> {
  if (!isObject(body)) throw invalid("invalid_body", "The body must be a JSON object.");
  const unknown = Object.keys(body).filter((key) => !allowed.includes(key));
  if (unknown.length > 0) throw invalid("invalid_body", `Unknown field: ${unknown.join(", ")}.`);
  return body;
}

function text(value: unknown, max: number, code: string, what: string, min = 1): string {
  if (typeof value !== "string" || value.length < min || value.length > max) throw invalid(code, `${what} must be ${min} to ${max} characters.`);
  return value;
}

function optionalText(value: unknown, max: number, code: string, what: string): string | null {
  if (value === null || value === undefined) return null;
  const checked = text(value, max, code, what, 0);
  return checked === "" ? null : checked;
}

function parseName(value: unknown): string {
  if (typeof value !== "string") throw invalid("invalid_name", "name must be 1 to 80 characters.");
  return text(value.replace(/\s+/g, " ").trim(), 80, "invalid_name", "name");
}

function parseScheduleBody(value: unknown, previous: StoredSchedule | null, nowMs: number): StoredSchedule {
  if (!isObject(value)) throw invalid("invalid_schedule", "schedule must be an object.");
  const unknown = Object.keys(value).filter((key) => !["intervalSeconds", "cron", "timezone", "prompt", "enabled"].includes(key));
  if (unknown.length > 0) throw invalid("invalid_schedule", `Unknown schedule field: ${unknown.join(", ")}.`);
  const hasInterval = value.intervalSeconds !== undefined && value.intervalSeconds !== null;
  const hasCron = value.cron !== undefined && value.cron !== null;
  if (hasInterval === hasCron) throw invalid("invalid_schedule", "A schedule takes exactly one of intervalSeconds and cron.");
  if (typeof value.prompt !== "string" || value.prompt.length < 1 || value.prompt.length > 20_000) {
    throw invalid("invalid_schedule", "The schedule prompt must be 1 to 20000 characters.");
  }
  if (value.enabled !== undefined && typeof value.enabled !== "boolean") throw invalid("invalid_schedule", "enabled must be true or false.");
  const common = { prompt: value.prompt, enabled: value.enabled !== false };
  if (hasInterval) {
    const seconds = value.intervalSeconds;
    if (value.timezone !== undefined && value.timezone !== null) throw invalid("invalid_schedule", "timezone goes only with cron.");
    if (typeof seconds !== "number" || !Number.isInteger(seconds) || seconds < 60 || seconds > 604_800) {
      throw invalid("invalid_schedule", "intervalSeconds must be a whole number from 60 to 604800.");
    }
    const same = previous !== null && "intervalSeconds" in previous && previous.intervalSeconds === seconds;
    return { intervalSeconds: seconds, ...common, anchorMs: same ? previous.anchorMs : nowMs };
  }
  if (typeof value.cron !== "string" || parseCron(value.cron) === null) throw invalid("invalid_schedule", "cron must be a five-field cron expression.");
  const timezone = value.timezone ?? "UTC";
  if (typeof timezone !== "string" || !validTimezone(timezone)) throw invalid("invalid_schedule", "timezone must be an IANA time zone.");
  return { cron: value.cron, timezone, ...common, anchorMs: previous?.anchorMs ?? nowMs };
}

function scheduleView(agent: FakeAgent, nowMs: number): Record<string, unknown> | null {
  const s = agent.schedule;
  if (s === null) return null;
  let nextAt: number | null = null;
  if (s.enabled) nextAt = "intervalSeconds" in s ? nextIntervalSlot(s.anchorMs, s.intervalSeconds, nowMs) : nextCronSlot(s.cron, s.timezone, nowMs);
  const lastRun = agent.lastRun === null ? null : {
    at: agent.lastRun.at, outcome: agent.lastRun.outcome,
    runStatus: agent.lastRun.runId === undefined ? agent.lastRun.runStatus : agent.runs.find((run) => run.runId === agent.lastRun?.runId)?.state ?? null,
  };
  const shape = "intervalSeconds" in s ? { kind: "interval", intervalSeconds: s.intervalSeconds } : { kind: "cron", cron: s.cron, timezone: s.timezone };
  return { ...shape, prompt: s.prompt, enabled: s.enabled, nextAt: nextAt === null ? null : iso(nextAt), lastRun };
}

/** The agent's workspace on its machine, as the platform names it (`/srv/cloud-agents/<agentId>/work`). */
export const fakeWorkspaceRoot = (agentId: string): string => `/srv/cloud-agents/${agentId}/work`;

function agentView(agent: FakeAgent, single: boolean): Record<string, unknown> {
  const view: Record<string, unknown> = {
    agentId: agent.agentId, sessionId: agent.sessionId, ownerUserId: FAKE_OWNER_USER_ID, name: agent.name, model: agent.model,
    workspaceRoot: fakeWorkspaceRoot(agent.agentId),
    desired: agent.desired, process: agent.process, container: agent.container, hostOnline: agent.hostOnline, keepOn: agent.keepOn,
    activeRunId: agent.activeRunId, lastError: agent.lastError, stoppedForCredits: agent.stoppedForCredits, outOfCredits: agent.outOfCredits,
    schedule: scheduleView(agent, Date.now()), createdAt: iso(agent.createdAt), updatedAt: iso(agent.updatedAt),
  };
  if (single) { view.instructions = agent.instructions; view.memory = agent.memory; } else {
    view.hasInstructions = agent.instructions !== null; view.hasMemory = agent.memory !== null;
  }
  return view;
}

const runView = (run: FakeRun): Record<string, unknown> => ({
  runId: run.runId, state: run.state, prompt: run.prompt, source: run.source, model: run.model, startedAt: iso(run.startedAt),
  endedAt: run.endedAt === null ? null : iso(run.endedAt), turns: run.turns, costCredits: 0, live: run.endedAt === null,
});

function pathMatches(pattern: string | RegExp, path: string): boolean {
  if (pattern instanceof RegExp) return pattern.test(path);
  const want = pattern.split("/");
  const got = path.split("/");
  return want.length === got.length && want.every((part, index) => part === "*" || part === got[index]);
}

function defaultScript(prompt: string): FakeRunStep[] {
  const answer = `Done: ${prompt}`;
  const cut1 = Math.ceil(answer.length / 3);
  const cut2 = Math.ceil((2 * answer.length) / 3);
  const deltas = [answer.slice(0, cut1), answer.slice(cut1, cut2), answer.slice(cut2)].filter((delta) => delta !== "");
  return [
    { type: "thinking", delta: "Working on it." },
    ...deltas.map((delta): FakeRunStep => ({ type: "text", delta })),
    { type: "turn", model: "", inputTokens: 120, cachedInputTokens: 0, outputTokens: 12, costUsd: null, durationMs: 40, stopReason: "end_turn" },
    { type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 0 },
  ];
}

export async function startFakeCloudAgents(options: FakeCloudAgentsOptions = {}): Promise<FakeCloudAgents> {
  const caps: FakeCapabilities & { status: 200 | 404 } = {
    enabled: options.enabled ?? true, createBlockedReason: options.createBlockedReason ?? null, pricePerMinuteCredits: 0, idleStopSeconds: 300,
    status: options.capabilitiesStatus ?? 200,
  };
  let models = options.models ?? DEFAULT_FAKE_MODELS;
  const wakeMs = options.wakeMs ?? 300;
  const keepOnStartMs = options.keepOnStartMs ?? 3_000;
  const pingMs = options.pingMs ?? 15_000;
  const stepMs = options.stepMs ?? 10;
  const agents = new Map<string, FakeAgent>();
  const requests: CloudAgentsRequest[] = [];
  const failures: { method: string; pattern: string | RegExp; status: number; body: unknown }[] = [];
  const wildcardScripts: FakeRunStep[][] = [];
  const hostWaiters = new Set<() => void>();
  const wakes: FakeWake[] = [];
  const workspace = createFakeWorkspace({ maxBytes: options.fileMaxBytes });
  let origin = "";
  let closed = false;

  const findAgent = (agentId: string): FakeAgent => {
    const agent = agents.get(agentId);
    if (!agent || caps.createBlockedReason === "key_has_no_owner") throw refuse(404, "agent_not_found", "No such agent.");
    return agent;
  };
  const mustAgent = (agentId: string): FakeAgent => {
    const agent = agents.get(agentId);
    if (!agent) throw new Error(`fake cloud agents: no agent ${agentId}`);
    return agent;
  };
  const findRun = (agent: FakeAgent, runId: string): FakeRun => {
    const run = agent.runs.find((candidate) => candidate.runId === runId);
    if (!run) throw refuse(404, "run_not_found", "No such run.");
    return run;
  };
  const touch = (agent: FakeAgent) => { agent.updatedAt = Date.now(); };

  const frame = (event: RunEvent) => `id: ${event.seq}\ndata: ${JSON.stringify(event)}\n\n`;

  function endStream(response: ServerResponse) {
    if (!response.writableEnded) response.end();
  }

  /** Records and broadcasts one event; a run_end settles the run. */
  function emit(agent: FakeAgent, run: FakeRun, body: FakeEventBody) {
    if (run.endedAt !== null || closed) return;
    const fields = body as Record<string, unknown>;
    const event: Record<string, unknown> & { seq: number; ts: number; type: string } = { ...fields, type: body.type, seq: run.events.length + 1, ts: Date.now() };
    if (event.type === "run_start") Object.assign(event, { runId: run.runId, model: run.model, prompt: run.prompt, attachments: [], restored: false, ...fields });
    if (event.type === "turn") { run.turns += 1; if (!event.model) event.model = run.model; }
    if (event.type === "run_end") {
      event.turns = typeof fields.turns === "number" && fields.turns > 0 ? fields.turns : run.turns;
      event.costUsd = 0;
      event.durationMs = Date.now() - run.startedAt;
    }
    run.events.push(event as unknown as RunEvent);
    for (const stream of run.streams) stream.write(frame(event as unknown as RunEvent));
    if (event.type === "run_end") {
      run.state = String(event.status);
      run.endedAt = Date.now();
      run.abort.abort();
      for (const resolve of run.holds.splice(0)) resolve();
      for (const stream of run.streams) endStream(stream);
      run.streams.clear();
      if (agent.activeRunId === run.runId) agent.activeRunId = null;
      if (agent.container === "starting") { agent.container = "stopped"; agent.process = null; }
      if (agent.desired === "running" && agent.container === "running") agent.process = "idle";
      touch(agent);
    }
  }

  /** Resolves after `ms`, or at once when the run is stopped. */
  const pause = (run: FakeRun, ms: number) => new Promise<void>((resolve) => {
    if (run.abort.signal.aborted) { resolve(); return; }
    const timer = setTimeout(resolve, ms);
    run.abort.signal.addEventListener("abort", () => { clearTimeout(timer); resolve(); }, { once: true });
  });
  const untilAborted = (run: FakeRun) => new Promise<void>((resolve) => {
    if (run.abort.signal.aborted) resolve(); else run.abort.signal.addEventListener("abort", () => resolve(), { once: true });
  });

  async function play(agent: FakeAgent, run: FakeRun, steps: FakeRunStep[]) {
    while (!agent.hostOnline && !run.abort.signal.aborted && !closed) {
      await Promise.race([new Promise<void>((resolve) => hostWaiters.add(resolve)), untilAborted(run)]);
    }
    if (agent.container !== "running") {
      if (agent.container !== "starting") wakes.push({ agentId: agent.agentId, reason: "run", at: Date.now() });
      agent.container = "starting"; agent.process = "starting"; touch(agent);
      await pause(run, wakeMs);
      if (run.endedAt !== null || closed) return;
      agent.container = "running";
    }
    agent.process = "busy"; run.state = "running"; touch(agent);
    if (!steps.some((step) => isEvent(step) && step.type === "run_start")) emit(agent, run, { type: "run_start" } as FakeEventBody);
    for (const step of steps) {
      if (run.endedAt !== null || closed) return;
      if (isEvent(step)) emit(agent, run, step);
      else if ("wait" in step) await pause(run, step.wait);
      else if ("waitFor" in step) await Promise.race([Promise.resolve(step.waitFor).catch(() => undefined), untilAborted(run)]);
      else if ("hold" in step) await Promise.race([new Promise<void>((resolve) => run.holds.push(resolve)), untilAborted(run)]);
      else { for (const stream of run.streams) endStream(stream); run.streams.clear(); }
    }
    emit(agent, run, { type: "run_end", status: "complete", turns: 0, costUsd: 0, durationMs: 0 });
  }

  function startRun(agent: FakeAgent, prompt: string, source: string | null): FakeRun {
    const run: FakeRun = {
      runId: randomUUID(), agentId: agent.agentId, prompt, source, model: agent.model, startedAt: Date.now(), endedAt: null, state: "starting",
      turns: 0, events: [], streams: new Set(), abort: new AbortController(), holds: [],
    };
    agent.runs.push(run);
    agent.activeRunId = run.runId;
    touch(agent);
    const script = agent.scripts.shift() ?? wildcardScripts.shift();
    const steps = script ?? defaultScript(prompt).map((step) => stepMs > 0 && isEvent(step) ? [{ wait: stepMs }, step] : [step]).flat();
    void play(agent, run, steps);
    return run;
  }

  function stopRun(agent: FakeAgent, run: FakeRun) {
    if (run.endedAt !== null) return;
    emit(agent, run, { type: "run_end", status: "aborted", turns: 0, costUsd: 0, durationMs: 0 });
  }

  function openStream(run: FakeRun, request: IncomingMessage, response: ServerResponse, query: Record<string, string>) {
    const header = request.headers["last-event-id"];
    const raw = query.after ?? (typeof header === "string" ? header : undefined);
    const after = raw !== undefined && /^\d+$/.test(raw) ? Number(raw) : 0;
    response.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache", connection: "keep-alive" });
    response.write("retry: 1000\n\n");
    for (const event of run.events) if (event.seq > after) response.write(frame(event));
    if (run.endedAt !== null) { response.end(); return; }
    run.streams.add(response);
    const ping = setInterval(() => { if (!response.writableEnded) response.write(": ping\n\n"); }, pingMs);
    response.on("close", () => { clearInterval(ping); run.streams.delete(response); });
  }

  function create(body: unknown): FakeAgent {
    const fields = only(body, ["name", "model", "keepOn", "instructions", "memory", "schedule", "seed"]);
    if (fields.seed !== undefined && fields.seed !== null) throw invalid("seed_not_supported", "Seeding an agent from a conversation is not available yet.");
    const name = parseName(fields.name);
    if (typeof fields.model !== "string" || fields.model === "") throw invalid("invalid_model", "model is required.");
    if (fields.keepOn !== undefined && typeof fields.keepOn !== "boolean") throw invalid("invalid_body", "keepOn must be true or false.");
    const instructions = optionalText(fields.instructions, 20_000, "invalid_instructions", "instructions");
    const memory = optionalText(fields.memory, 100_000, "invalid_memory", "memory");
    const now = Date.now();
    const schedule = fields.schedule === undefined || fields.schedule === null ? null : parseScheduleBody(fields.schedule, null, now);
    if (!models.some((row) => row.slug === fields.model && row.playground_agent_allowed)) {
      throw refuse(403, "agent_model_restricted", `The model ${fields.model} cannot run as an agent.`);
    }
    if (caps.createBlockedReason === "verification_required") throw refuse(402, "verification_required", "Verify a card to create cloud agents.");
    if (caps.createBlockedReason === "no_host_capacity") throw refuse(409, "no_host_capacity", "No machine has room for another agent right now.");
    if (caps.createBlockedReason !== null) throw refuse(403, caps.createBlockedReason, `Cannot create an agent: ${caps.createBlockedReason}.`);
    const agent: FakeAgent = {
      agentId: randomUUID(), sessionId: randomUUID(), name, model: fields.model, desired: "running", process: null, container: "stopped",
      hostOnline: true, keepOn: fields.keepOn === true, lastError: null, stoppedForCredits: false, outOfCredits: false, activeRunId: null, schedule, lastRun: null,
      createdAt: now, updatedAt: now, instructions, memory, runs: [], usage: structuredClone(DEFAULT_USAGE), scripts: [],
    };
    agents.set(agent.agentId, agent);
    return agent;
  }

  function update(agent: FakeAgent, body: unknown) {
    const fields = only(body, ["name", "desired", "keepOn", "schedule", "instructions", "memory"]);
    if (Object.keys(fields).length === 0) throw invalid("invalid_body", "Nothing to change.");
    const name = fields.name === undefined ? undefined : parseName(fields.name);
    if (fields.desired !== undefined && fields.desired !== "running" && fields.desired !== "stopped") throw invalid("invalid_body", "desired must be running or stopped.");
    if (fields.keepOn !== undefined && typeof fields.keepOn !== "boolean") throw invalid("invalid_body", "keepOn must be true or false.");
    const instructions = fields.instructions === undefined ? undefined : optionalText(fields.instructions, 20_000, "invalid_instructions", "instructions");
    const memory = fields.memory === undefined ? undefined : optionalText(fields.memory, 100_000, "invalid_memory", "memory");
    const schedule = fields.schedule === undefined ? undefined : fields.schedule === null ? null : parseScheduleBody(fields.schedule, agent.schedule, Date.now());
    if (name !== undefined) agent.name = name;
    if (fields.keepOn !== undefined) agent.keepOn = fields.keepOn as boolean;
    if (instructions !== undefined) agent.instructions = instructions;
    if (memory !== undefined) agent.memory = memory;
    if (schedule !== undefined) agent.schedule = schedule;
    if (fields.desired === "running") { agent.desired = "running"; agent.stoppedForCredits = false; }
    // As the platform: Keep on answers with the agent still stopped, then the container starts on its own a little later.
    if (fields.keepOn === true && agent.desired === "running" && agent.hostOnline && agent.container === "stopped") {
      setTimeout(() => {
        if (closed || !agent.keepOn || agent.container !== "stopped" || agent.desired !== "running") return;
        agent.container = "starting"; agent.process = "starting"; touch(agent);
        setTimeout(() => { if (agent.container === "starting") { agent.container = "running"; agent.process = agent.activeRunId === null ? "idle" : "busy"; touch(agent); } }, wakeMs);
      }, keepOnStartMs);
    }
    if (fields.desired === "stopped") {
      agent.desired = "stopped";
      const live = agent.runs.find((run) => run.runId === agent.activeRunId);
      if (live) stopRun(agent, live);
      agent.container = "stopped"; agent.process = null;
    }
    touch(agent);
  }

  function history(agent: FakeAgent, query: Record<string, string>): Record<string, unknown> {
    const limit = query.limit === undefined ? 10 : Number(query.limit);
    if (!Number.isInteger(limit) || limit < 1 || limit > 20) throw new Refusal(422, { detail: [{ loc: ["query", "limit"], msg: "limit must be 1 to 20" }] });
    let end = agent.runs.length;
    if (query.before !== undefined) end = agent.runs.indexOf(findRun(agent, query.before));
    const page = agent.runs.slice(Math.max(0, end - limit), end);
    return {
      turns: page.map((run) => ({ run: runView(run), events: run.events })),
      hasEarlier: end - page.length > 0,
      before: page[0]?.runId ?? null,
    };
  }

  function capabilities(): Record<string, unknown> {
    if (!caps.enabled) {
      return { enabled: false, canCreate: false, createBlockedReason: null, verificationRequired: false, pricePerMinuteCredits: null, idleStopSeconds: null, models: null, limits: null };
    }
    return {
      enabled: true, canCreate: caps.createBlockedReason === null, createBlockedReason: caps.createBlockedReason,
      verificationRequired: caps.createBlockedReason === "verification_required",
      pricePerMinuteCredits: caps.pricePerMinuteCredits, idleStopSeconds: caps.idleStopSeconds,
      models: { source: "/api/models", eligible: "a model whose playground_agent_allowed is true" }, limits: LIMITS,
    };
  }

  /** Starts a stopped container for a file request (a request arriving while it starts waits for it). */
  async function wakeForFiles(agent: FakeAgent) {
    if (agent.container !== "running" && agent.container !== "starting") {
      wakes.push({ agentId: agent.agentId, reason: "files", at: Date.now() });
      agent.container = "starting"; agent.process = "starting"; touch(agent);
      await new Promise((resolve) => setTimeout(resolve, wakeMs));
      if (agent.container === "starting") { agent.container = "running"; agent.process = agent.activeRunId === null ? "idle" : "busy"; touch(agent); }
    }
    while (agent.container === "starting" && !closed) await new Promise((resolve) => setTimeout(resolve, 5));
  }

  /** The Files routes: path checks, then the agent's state, then the wake, then the machine's answer. */
  async function files(agent: FakeAgent, section: "files" | "content", query: Record<string, string>): Promise<[number, unknown]> {
    const malformed = validateFilePaths(section, query);
    if (malformed) return malformed;
    if (agent.desired === "stopped") throw refuse(409, "agent_stopped", "The agent is turned off. Turn it on to see its files.");
    if (!agent.hostOnline) throw refuse(409, "host_offline", "The agent's machine is not reporting right now. Try again shortly.");
    await wakeForFiles(agent);
    // Turned off while the container started: the machine is not asked.
    if ((agent as FakeAgentState).desired === "stopped") throw refuse(409, "agent_stopped", "The agent is turned off. Turn it on to see its files.");
    return section === "files" ? workspace.listFiles(agent.agentId, query) : workspace.fileContent(agent.agentId, query, origin);
  }

  /** Answers one request: a `[status, body]` to send as JSON, or "sse" when the stream took the response. */
  async function route(method: string, path: string, query: Record<string, string>, body: unknown, request: IncomingMessage, response: ServerResponse): Promise<[number, unknown] | "sse"> {
    if (path === "/api/models" && method === "GET") return catalogPage(models.map((fields) => catalogRow(fields)), query);
    const base = "/api/cloud-agents";
    if (path !== base && !path.startsWith(`${base}/`)) return [404, { error: "Not found" }];
    const parts = path.slice(base.length).split("/").filter((part) => part !== "").map(decodeURIComponent);
    if (parts.length === 1 && parts[0] === "capabilities" && method === "GET") {
      return caps.status === 404 ? [404, { error: "Not found" }] : [200, capabilities()];
    }
    if (!caps.enabled) return [404, { error: "Not found" }];
    const [agentId, section, runId, action] = parts;
    if (agentId === undefined) {
      if (method === "GET") {
        const scope = query.scope ?? "mine";
        if (scope !== "mine" && scope !== "org") throw invalid("invalid_body", "scope must be mine or org.");
        if (scope === "org" && options.orgAdmin !== true) throw refuse(403, "admin_required", "Only an organization admin can list every agent.");
        const list = caps.createBlockedReason === "key_has_no_owner" ? [] : [...agents.values()].reverse();
        return [200, { agents: list.map((agent) => agentView(agent, false)), scope }];
      }
      if (method === "POST") { const agent = create(body); return [201, { agent: agentView(agent, true), sessionId: agent.sessionId }]; }
      return [405, { error: "Method not allowed" }];
    }
    const agent = findAgent(agentId);
    if (section === undefined) {
      if (method === "GET") return [200, { agent: agentView(agent, true) }];
      if (method === "PATCH") { update(agent, body); return [200, { agent: agentView(agent, true) }]; }
      if (method === "DELETE") {
        const live = agent.runs.find((run) => run.runId === agent.activeRunId);
        if (live) stopRun(agent, live);
        agents.delete(agent.agentId);
        workspace.drop(agent.agentId);
        return [204, null];
      }
    } else if (section === "files" && method === "GET" && (runId === undefined || (runId === "content" && action === undefined))) {
      return files(agent, runId === "content" ? "content" : "files", query);
    } else if (section === "history" && runId === undefined && method === "GET") {
      return [200, history(agent, query)];
    } else if (section === "usage" && runId === undefined && method === "GET") {
      const window = query.window ?? "30d";
      const span = WINDOW_MS[window];
      if (span === undefined) throw new Refusal(422, { detail: [{ loc: ["query", "window"], msg: "window must be 24h, 7d or 30d" }] });
      return [200, { window, since: iso(Date.now() - span), ...structuredClone(agent.usage) }];
    } else if (section === "runs" && runId === undefined && method === "POST") {
      const prompt = text(only(body, ["prompt"]).prompt, 60_000, "invalid_prompt", "prompt");
      if (agent.desired === "stopped") throw refuse(409, "agent_stopped", "The agent is turned off. Turn it on to send a message.");
      if (agent.activeRunId !== null) throw refuse(409, "run_active", "The previous turn is still working. Steer or stop it.");
      return [202, { run: runView(startRun(agent, prompt, null)) }];
    } else if (section === "runs" && runId !== undefined) {
      const run = findRun(agent, runId);
      if (action === "steer" && method === "POST") {
        const steer = text(only(body, ["text"]).text, 20_000, "invalid_text", "text");
        if (run.endedAt !== null) throw refuse(409, "run_ended", "That turn already finished.");
        emit(agent, run, { type: "user_message", text: steer });
        return [200, { ok: true }];
      }
      if (action === "stop" && method === "POST") { stopRun(agent, run); return [200, { ok: true }]; }
      if (action === "events" && method === "GET") { openStream(run, request, response, query); return "sse"; }
    }
    return [404, { error: "Not found" }];
  }

  const sockets = new Set<import("node:net").Socket>();
  const server: Server = createServer((incoming, response) => {
    if (incoming.method === "GET" && workspace.serveStorage(new URL(incoming.url ?? "/", "http://fake").pathname, response)) {
      // Storage is another host in production: no key, no failNext, not recorded as an API request.
      incoming.resume();
      return;
    }
    const chunks: Buffer[] = [];
    incoming.on("data", (chunk: Buffer) => chunks.push(chunk));
    incoming.on("end", () => {
      const url = new URL(incoming.url ?? "/", "http://fake");
      const rawBody = Buffer.concat(chunks).toString("utf8");
      let body: unknown;
      if (rawBody !== "") { try { body = JSON.parse(rawBody); } catch { body = rawBody; } }
      const method = incoming.method ?? "GET";
      const query = Object.fromEntries(url.searchParams.entries());
      requests.push({ method, path: url.pathname, query, authorization: incoming.headers.authorization, body });
      const send = (status: number, payload: unknown) => {
        if (status === 204 || payload === null) { response.writeHead(status); response.end(); return; }
        response.writeHead(status, { "content-type": "application/json" });
        response.end(JSON.stringify(payload));
      };
      const failure = failures.findIndex((entry) => entry.method === method && pathMatches(entry.pattern, url.pathname));
      if (failure !== -1) {
        const [entry] = failures.splice(failure, 1);
        if (entry!.status === 0) incoming.socket.destroy(); else send(entry!.status, entry!.body ?? null);
        return;
      }
      if (!/^Bearer xpl_\S+$/.test(incoming.headers.authorization ?? "")) {
        send(401, { error: "An organization API key (Bearer xpl_...) is required.", code: "key_required" });
        return;
      }
      route(method, url.pathname, query, body, incoming, response).then(
        (answer) => { if (answer !== "sse" && !response.writableEnded) send(answer[0], answer[1]); },
        (error: unknown) => {
          if (response.writableEnded) return;
          if (error instanceof Refusal) send(error.status, error.body);
          else send(500, { error: (error as Error).message, code: "internal" });
        });
    });
  });
  server.on("connection", (socket) => { sockets.add(socket); socket.on("close", () => sockets.delete(socket)); });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  origin = `http://127.0.0.1:${port}`;

  return {
    origin,
    requests,
    calls: (method, path) => requests.filter((request) => request.method === method && request.path === path),
    agents: () => [...agents.values()].reverse().map((agent) => agentView(agent, true)),
    runs: (agentId) => mustAgent(agentId).runs.map((run) => ({ run: runView(run), events: [...run.events] })),
    setCapabilities(partial) {
      if (partial.enabled !== undefined) caps.enabled = partial.enabled;
      if (partial.createBlockedReason !== undefined) caps.createBlockedReason = partial.createBlockedReason;
      if (partial.pricePerMinuteCredits !== undefined) caps.pricePerMinuteCredits = partial.pricePerMinuteCredits;
      if (partial.idleStopSeconds !== undefined) caps.idleStopSeconds = partial.idleStopSeconds;
      if (partial.status !== undefined) caps.status = partial.status;
      if (partial.verificationRequired === true) caps.createBlockedReason = "verification_required";
      if (partial.verificationRequired === false && caps.createBlockedReason === "verification_required") caps.createBlockedReason = null;
    },
    setModels(rows) { models = rows; },
    setAgentState(agentId, partial) {
      const agent = mustAgent(agentId);
      Object.assign(agent, partial);
      touch(agent);
      if (agent.hostOnline) { for (const wake of [...hostWaiters]) wake(); hostWaiters.clear(); }
    },
    setUsage(agentId, usage) {
      const agent = mustAgent(agentId);
      if (usage.container !== undefined) agent.usage.container = { ...usage.container };
      if (usage.tokens !== undefined) agent.usage.tokens = usage.tokens === null ? null : { ...usage.tokens };
    },
    setLastRun(agentId, lastRun) { const agent = mustAgent(agentId); agent.lastRun = lastRun === null ? null : { ...lastRun }; touch(agent); },
    scriptNextRun(agentId, steps) {
      if (agentId === "*") wildcardScripts.push(steps); else mustAgent(agentId).scripts.push(steps);
    },
    forceRunStatus(agentId, status, code, message) {
      const steps: FakeRunStep[] = [];
      if (code !== undefined || message !== undefined) steps.push({ type: "error", message: message ?? `The turn ended: ${status}.`, ...code === undefined ? {} : { code } });
      steps.push({ type: "run_end", status, turns: 0, costUsd: 0, durationMs: 0 });
      mustAgent(agentId).scripts.push(steps);
    },
    failNext(method, pathPattern, status, body) { failures.push({ method: method.toUpperCase(), pattern: pathPattern, status, body }); },
    release(agentId) {
      for (const run of mustAgent(agentId).runs) for (const resolve of run.holds.splice(0)) resolve();
    },
    fireSchedule(agentId) {
      const agent = mustAgent(agentId);
      if (agent.schedule === null) throw new Error(`fake cloud agents: agent ${agentId} has no schedule`);
      const at = iso(Date.now());
      agent.schedule.anchorMs = Date.now();
      let outcome = "started";
      if (agent.desired === "stopped") outcome = "skipped_stopped";
      else if (!agent.hostOnline) outcome = "skipped_offline";
      else if (agent.activeRunId !== null) outcome = "skipped_busy";
      if (outcome !== "started") { agent.lastRun = { at, outcome, runStatus: null }; touch(agent); return null; }
      const run = startRun(agent, agent.schedule.prompt, "schedule");
      agent.lastRun = { at, outcome, runStatus: run.state, runId: run.runId };
      return run.runId;
    },
    wakes,
    setFiles(agentId, files, mtimeMs) { mustAgent(agentId); workspace.setFiles(agentId, files, mtimeMs); },
    setFileSize(agentId, path, bytes) { mustAgent(agentId); workspace.setFileSize(agentId, path, bytes); },
    setOutsideWorkspace(agentId, paths) { mustAgent(agentId); workspace.setOutsideWorkspace(agentId, paths); },
    corruptNextDownload(agentId) { mustAgent(agentId); workspace.corruptNextDownload(agentId); },
    expireLinks() { workspace.expireLinks(); },
    async close() {
      closed = true;
      for (const agent of agents.values()) for (const run of agent.runs) { run.abort.abort(); for (const resolve of run.holds.splice(0)) resolve(); }
      for (const wake of hostWaiters) wake();
      hostWaiters.clear();
      for (const socket of sockets) socket.destroy();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}
