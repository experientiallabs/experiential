/**
 * Cloud sessions (cloud agents) across the renderer boundary. The key and the HTTP client stay in
 * the host (main/cloud-sessions.ts); the renderer asks through `window.desktop.cloud`, whose calls
 * answer a `CloudResult` so the server's machine code survives IPC (an Error thrown across the
 * bridge keeps only its message).
 */
import type {
  CloudAgent, CloudCapabilities, CloudFileList, CloudModel, CloudRun, CloudRunEvent, CloudUsage, CloudUsageWindow, CreateCloudAgent, UpdateCloudAgent
} from "../../src/platform/cloud-agents-types.js";

export type {
  CloudAgent, CloudCapabilities, CloudFileEntry, CloudFileList, CloudLastRun, CloudModel, CloudRun, CloudRunEvent, CloudSchedule, CloudScheduleBody, CloudUsage, CloudUsageWindow,
  CreateCloudAgent, UpdateCloudAgent
} from "../../src/platform/cloud-agents-types.js";

/** Why a cloud call failed: the server's code (or `offline`, `timeout`, `not_signed_in`, ...), its status, and its sentence. */
export interface CloudFailure { code: string; status: number; message: string }
export type CloudResult<T> = { ok: true; value: T } | { ok: false; error: CloudFailure };

/** One turn of a cloud session as the transcript shows it. */
export interface CloudTurn { run: CloudRun; events: CloudRunEvent[] }
export interface CloudHistoryPage { turns: CloudTurn[]; hasEarlier: boolean; before: string | null }

/** A cloud file read for viewing: text or a picture when the app can show it, else only its facts (Download saves it). */
export interface CloudFilePreview { path: string; name: string; size: number; contentType: string; text?: string; image?: string }

export interface CloudApi {
  /** Whether this account has cloud sessions; `refresh` reads the server again instead of the last answer. */
  capabilities(refresh?: boolean): Promise<CloudResult<CloudCapabilities>>;
  list(): Promise<CloudResult<CloudAgent[]>>;
  get(agentId: string): Promise<CloudResult<CloudAgent>>;
  models(): Promise<CloudResult<CloudModel[]>>;
  /** Creates an agent; with `firstMessage`, sends it as the first turn (context the API cannot seed yet). */
  create(body: CreateCloudAgent, firstMessage?: string): Promise<CloudResult<{ agent: CloudAgent; runId: string | null }>>;
  update(agentId: string, patch: UpdateCloudAgent): Promise<CloudResult<CloudAgent>>;
  remove(agentId: string): Promise<CloudResult<null>>;
  /** Starts a turn; the host streams its events as `cloud-events`. */
  send(agentId: string, prompt: string): Promise<CloudResult<CloudRun>>;
  steer(agentId: string, runId: string, text: string): Promise<CloudResult<null>>;
  stop(agentId: string, runId: string): Promise<CloudResult<null>>;
  history(agentId: string, before?: string | null): Promise<CloudResult<CloudHistoryPage>>;
  usage(agentId: string, window: CloudUsageWindow): Promise<CloudResult<CloudUsage>>;
  /** A directory of the agent's workspace. Wakes a sleeping machine (billed): only when the person opens Files. */
  files(agentId: string, dir?: string, recursive?: boolean): Promise<CloudResult<CloudFileList>>;
  /** Downloads one file (checked against its sha256) for viewing. */
  openFile(agentId: string, path: string): Promise<CloudResult<CloudFilePreview>>;
  /** Downloads one file (checked) and saves it where the person chooses; the saved path, or null when cancelled. */
  saveFile(agentId: string, path: string): Promise<CloudResult<string | null>>;
  /** Shows a file `saveFile` saved in this session in Finder (or the system's file manager); any other path is refused. */
  revealSaved(path: string): Promise<CloudResult<null>>;
  /** Opens the platform's card verification in the browser (creating cloud agents needs a verified card). */
  openVerification(): Promise<CloudResult<null>>;
  /** Streams the run from after `after` (the open chat's turn in progress); idempotent. */
  watch(agentId: string, runId: string, after: number): Promise<CloudResult<null>>;
}

export type CloudEvent =
  /** New events of a run, in seq order. */
  | { type: "cloud-events"; agentId: string; runId: string; events: CloudRunEvent[] }
  /** The agents as last read (a poll or a change). */
  | { type: "cloud-agents"; agents: CloudAgent[] }
  /** A run's stream ended (`run_end` seen) or gave up (`failed`, with why). Reconnects are silent. */
  | { type: "cloud-stream"; agentId: string; runId: string; state: "ended" | "failed"; error?: CloudFailure };

export const CLOUD_FEATURE_ID = "cloud";
/** A Crew bot that is a cloud agent carries `extensions.cloud = { agentId }`. */
export interface CloudBotLink { agentId: string }
