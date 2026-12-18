/**
 * The client side of the Crew desktop app's local control socket, used by `exp-code crew` and its
 * MCP server.
 *
 * The app writes `<data>/crew/share/control.json` (where its Unix socket is) and
 * `<data>/crew/share/control-token` (a JSON string of 64 hex characters), both readable only by the
 * user. Requests and replies are single JSON lines: `{"id":1,"token":"...","method":"list","params":{}}`
 * and `{"id":1,"result":...}` or `{"id":1,"error":{"code":"busy","message":"..."}}`. The CLI does not
 * import the desktop package; the constants below are pinned to it by name.
 */

import { readFile } from "node:fs/promises";
import { connect, type Socket } from "node:net";
import { homedir } from "node:os";
import { join } from "node:path";

/** The Crew app's profile directory name (agent/desktop/src/main/variant.ts, `variantProfileName`). */
export const CREW_PROFILE_NAME = "EXP Code Crew";
/** Moves the desktop app's profile (agent/desktop/src/main/index.ts). */
export const CREW_DATA_ENV = "EXP_CODE_DESKTOP_DATA";
/** The discovery and token files (agent/desktop/src/main/crew/control.ts). */
export const CONTROL_FILE = "control.json";
export const CONTROL_TOKEN_FILE = "control-token";
/** The protocol this client speaks (agent/desktop/src/main/crew/control.ts, `CONTROL_PROTOCOL`). */
export const CONTROL_PROTOCOL = 1;
/** Longest reply line accepted from the app. */
export const MAX_REPLY_LINE = 8 * 1024 * 1024;
/** The app's message size limit (agent/desktop/src/main/crew/control-api.ts, `MAX_CONTROL_TEXT`). */
export const MAX_CONTROL_TEXT = 100_000;
/** The app's longest wait (agent/desktop/src/main/crew/control-api.ts, `MAX_WAIT_MS`). */
export const MAX_WAIT_MS = 60 * 60 * 1000;

/** What to tell someone whose app is not running. */
export const NOT_RUNNING_MESSAGE = "The Crew app is not running. Open exp-code Crew first (EXP_CODE_DESKTOP_VARIANT=crew), then try again.";

/** Error codes the app sends (agent/desktop/src/main/crew/control.ts, `controlErrorCodes`). */
export const serverErrorCodes = ["invalid", "unauthorized", "not_found", "busy", "needs_input", "timeout", "failed", "unavailable"] as const;
/** The app's codes, plus `not_running` (no app to reach) and `closed` (the app went away mid-request). */
export type CrewErrorCode = (typeof serverErrorCodes)[number] | "not_running" | "closed" | "aborted";

/** A refusal or failure, with a code the CLI maps to an exit status. */
export class CrewControlError extends Error {
  constructor(
    readonly code: CrewErrorCode,
    message: string
  ) {
    super(message);
    this.name = "CrewControlError";
  }
}

/** Where the app said its socket is (agent/desktop/src/main/crew/control.ts, `ControlDiscovery`). */
export interface CrewDiscovery {
  protocol: number;
  socket: string;
  pid: number;
  version: string;
  token: string;
}

/**
 * The Crew app's profile directory: `--data-dir`, else `EXP_CODE_DESKTOP_DATA`, else Electron's
 * default profile for Crew on this platform.
 */
export function resolveCrewDataDir(
  flag: string | undefined,
  env: NodeJS.ProcessEnv,
  platform: NodeJS.Platform = process.platform,
  home: string = homedir()
): string {
  if (flag !== undefined && flag !== "") return flag;
  const fromEnv = env[CREW_DATA_ENV];
  if (fromEnv !== undefined && fromEnv.trim() !== "") return fromEnv;
  if (platform === "darwin") return join(home, "Library", "Application Support", CREW_PROFILE_NAME);
  const config = env.XDG_CONFIG_HOME !== undefined && env.XDG_CONFIG_HOME !== "" ? env.XDG_CONFIG_HOME : join(home, ".config");
  return join(config, CREW_PROFILE_NAME);
}

/** The directory the app writes the discovery and token files to. */
export function crewShareDir(dataDir: string): string {
  return join(dataDir, "crew", "share");
}

/** Read the discovery file and the token; a missing file means the app is not running. */
export async function readCrewDiscovery(dataDir: string): Promise<CrewDiscovery> {
  const dir = crewShareDir(dataDir);
  const read = async (name: string): Promise<unknown> => {
    let text: string;
    try {
      text = await readFile(join(dir, name), "utf8");
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") throw new CrewControlError("not_running", NOT_RUNNING_MESSAGE);
      throw new CrewControlError("unavailable", `Could not read ${join(dir, name)}: ${(error as Error).message}`);
    }
    try {
      return JSON.parse(text) as unknown;
    } catch {
      throw new CrewControlError("unavailable", `${join(dir, name)} is damaged. Restart the Crew app.`);
    }
  };
  const discovery = await read(CONTROL_FILE);
  const token = await read(CONTROL_TOKEN_FILE);
  if (typeof discovery !== "object" || discovery === null) throw new CrewControlError("unavailable", `${join(dir, CONTROL_FILE)} is damaged. Restart the Crew app.`);
  const record = discovery as Record<string, unknown>;
  if (record.protocol !== CONTROL_PROTOCOL) {
    throw new CrewControlError("unavailable", `The Crew app speaks control protocol ${String(record.protocol)}; this exp-code speaks ${CONTROL_PROTOCOL}. Update the one that is older.`);
  }
  if (typeof record.socket !== "string" || record.socket === "") throw new CrewControlError("unavailable", `${join(dir, CONTROL_FILE)} names no socket. Restart the Crew app.`);
  if (typeof token !== "string" || !/^[0-9a-f]{64}$/.test(token)) throw new CrewControlError("unavailable", `${join(dir, CONTROL_TOKEN_FILE)} is damaged. Restart the Crew app.`);
  return {
    protocol: CONTROL_PROTOCOL,
    socket: record.socket,
    pid: typeof record.pid === "number" ? record.pid : 0,
    version: typeof record.version === "string" ? record.version : "",
    token
  };
}

interface Pending {
  resolve(value: unknown): void;
  reject(error: Error): void;
}

/** One connection to the app's control socket. Requests on it may overlap. */
export class CrewControlClient {
  private readonly pending = new Map<number, Pending>();
  private nextId = 1;
  private buffer = "";
  private closedError: CrewControlError | null = null;

  private constructor(
    private readonly socket: Socket,
    private readonly token: string,
    /** The app's version, from the discovery file. */
    readonly appVersion: string
  ) {
    socket.setEncoding("utf8");
    socket.on("data", (chunk: string) => this.receive(chunk));
    socket.on("error", () => undefined);
    socket.on("close", () => this.fail(new CrewControlError("closed", "The Crew app closed the connection. It may have quit; open it and try again.")));
  }

  /** Connect to the app named by the discovery file. */
  static async connect(discovery: CrewDiscovery): Promise<CrewControlClient> {
    const socket = await new Promise<Socket>((resolve, reject) => {
      const socket = connect(discovery.socket);
      const onError = (error: NodeJS.ErrnoException): void => {
        socket.destroy();
        if (error.code === "ENOENT" || error.code === "ECONNREFUSED") reject(new CrewControlError("not_running", NOT_RUNNING_MESSAGE));
        else if (error.code === "EACCES" || error.code === "EPERM") reject(new CrewControlError("unauthorized", `Not allowed to open the Crew app's socket (${error.code}).`));
        else reject(new CrewControlError("unavailable", `Could not reach the Crew app: ${error.message}`));
      };
      socket.once("error", onError);
      socket.once("connect", () => {
        socket.off("error", onError);
        resolve(socket);
      });
    });
    return new CrewControlClient(socket, discovery.token, discovery.version);
  }

  /** Discover the app in `dataDir` and connect to it. */
  static async open(dataDir: string): Promise<CrewControlClient> {
    return CrewControlClient.connect(await readCrewDiscovery(dataDir));
  }

  /** Send one request and wait for its reply. An abort rejects at once and leaves the app's work running. */
  request(method: string, params: Record<string, unknown> = {}, signal?: AbortSignal): Promise<unknown> {
    if (this.closedError !== null) return Promise.reject(this.closedError);
    if (signal?.aborted === true) return Promise.reject(new CrewControlError("aborted", "Cancelled."));
    const id = this.nextId++;
    return new Promise<unknown>((resolve, reject) => {
      const onAbort = (): void => {
        this.pending.delete(id);
        reject(new CrewControlError("aborted", "Cancelled."));
      };
      signal?.addEventListener("abort", onAbort, { once: true });
      this.pending.set(id, {
        resolve: (value) => {
          signal?.removeEventListener("abort", onAbort);
          resolve(value);
        },
        reject: (error) => {
          signal?.removeEventListener("abort", onAbort);
          reject(error);
        }
      });
      this.socket.write(`${JSON.stringify({ id, token: this.token, method, params })}\n`);
    });
  }

  /** Close the connection; requests still waiting are rejected. */
  close(): void {
    this.fail(new CrewControlError("closed", "The connection was closed."));
    this.socket.destroy();
  }

  private fail(error: CrewControlError): void {
    this.closedError ??= error;
    const waiting = [...this.pending.values()];
    this.pending.clear();
    for (const entry of waiting) entry.reject(this.closedError);
  }

  private receive(chunk: string): void {
    this.buffer += chunk;
    let newline: number;
    while ((newline = this.buffer.indexOf("\n")) >= 0) {
      const line = this.buffer.slice(0, newline).trim();
      this.buffer = this.buffer.slice(newline + 1);
      if (line !== "") this.dispatch(line);
    }
    if (this.buffer.length > MAX_REPLY_LINE) {
      this.fail(new CrewControlError("failed", "The Crew app sent a reply larger than 8 MB."));
      this.socket.destroy();
    }
  }

  private dispatch(line: string): void {
    let reply: unknown;
    try {
      reply = JSON.parse(line) as unknown;
    } catch {
      this.fail(new CrewControlError("failed", "The Crew app sent a reply that is not JSON."));
      this.socket.destroy();
      return;
    }
    if (typeof reply !== "object" || reply === null) return;
    const { id, result, error } = reply as { id?: unknown; result?: unknown; error?: unknown };
    if (typeof id !== "number") {
      // A reply without an id is the app refusing the whole connection.
      if (error !== undefined) this.fail(toError(error));
      return;
    }
    const entry = this.pending.get(id);
    if (entry === undefined) return;
    this.pending.delete(id);
    if (error !== undefined && error !== null) entry.reject(toError(error));
    else entry.resolve(result ?? null);
  }
}

function toError(value: unknown): CrewControlError {
  const record = typeof value === "object" && value !== null ? (value as Record<string, unknown>) : {};
  const code = typeof record.code === "string" && (serverErrorCodes as readonly string[]).includes(record.code) ? (record.code as CrewErrorCode) : "failed";
  const message = typeof record.message === "string" && record.message !== "" ? record.message : "The Crew app refused the request.";
  return new CrewControlError(code, message);
}

/** Open a connection, run `use`, and close the connection whatever happens. */
export async function withCrewControl<T>(dataDir: string, use: (client: CrewControlClient) => Promise<T>): Promise<T> {
  const client = await CrewControlClient.open(dataDir);
  try {
    return await use(client);
  } finally {
    client.close();
  }
}

// ---------------------------------------------------------------------------
// Result shapes (agent/desktop/src/main/crew/control-api.ts, runs.ts, transcript.ts)
// ---------------------------------------------------------------------------

/** How a run ended, or why a wait returned (agent/desktop/src/main/crew/runs.ts, `WaitStatus`). */
export type CrewWaitStatus = "complete" | "aborted" | "limit" | "error" | "interrupted" | "needs_input" | "timeout";

/** One turn of a conversation (agent/desktop/src/main/crew/transcript.ts, `TurnSummary`). */
export interface CrewTurnSummary {
  runId: string;
  at: number | null;
  prompt: string;
  reply: string;
  tools: string[];
  status: "complete" | "aborted" | "limit" | "error" | "interrupted" | "running";
  question?: { text: string; options: string[] };
  credits: number | null;
  error?: string;
}

/** A bot or channel as the app describes it in replies. */
export interface CrewTargetRef {
  kind: "bot" | "channel";
  id: string;
  name: string;
}

/** What `wait` (and `send` with `wait`) answers. */
export interface CrewWaitOutcome {
  target: CrewTargetRef;
  status: CrewWaitStatus;
  runId: string;
  turn: CrewTurnSummary | null;
  approval?: { tool: string; provider: string };
}

/** What `health` answers. */
export interface CrewHealth {
  protocol: number;
  version: string;
  signedIn: boolean;
  models: number;
  bots: number;
  channels: number;
  running: number;
}

/** What `list` answers. */
export interface CrewList {
  bots: { id: string; name: string; role: string; model: string; color: string; working: boolean; unread: number; hidden?: boolean }[];
  channels: { id: string; name: string; lead: string; members: string[]; responder: string; working: boolean; unread: number }[];
}

/** What `models` answers. */
export type CrewModels = { id: string; name?: string; resolvesTo?: string }[];

/** What `messages` answers. */
export interface CrewMessages {
  target: CrewTargetRef;
  messages: (CrewTurnSummary & { from: string })[];
}

/** One bot or channel in an apply plan (agent/desktop/src/main/crew/share-build.ts, `PlannedBot`). */
export interface CrewPlannedItem {
  source: string;
  name: string;
  action: "add" | "rename" | "update" | "unchanged";
  model?: string;
  modelNote?: string;
}

/** What `apply` answers (agent/desktop/src/main/crew/share-build.ts, `ImportPlan`). */
export interface CrewApplyResult {
  plan: { kind: string; name: string; mode: string; bots: CrewPlannedItem[]; channels: CrewPlannedItem[]; removedSecrets: number };
  result?: { bots: string[]; channels: string[]; updated: number; pendingSkills: number; enabledSkills: number };
}

/** What waits for the user when a wait ended on `needs_input`, in one sentence. */
export function describeWaitingInput(outcome: CrewWaitOutcome): string {
  const name = outcome.target.name;
  if (outcome.approval !== undefined) return `${name} is waiting for approval to use ${outcome.approval.tool} (${outcome.approval.provider}). The user answers it in the Crew app.`;
  const question = outcome.turn?.question;
  if (question !== undefined) {
    const options = question.options.length > 0 ? ` Options: ${question.options.join("; ")}.` : "";
    return `${name} asked: ${question.text}${options} The user answers it in the Crew app, or by sending a reply.`;
  }
  return `${name} is waiting for the user. Answer it in the Crew app.`;
}

/** Why a run did not complete, in one sentence; undefined when it completed or still runs. */
export function describeRunEnding(outcome: CrewWaitOutcome): string | undefined {
  const name = outcome.target.name;
  const detail = outcome.turn?.error !== undefined && outcome.turn.error !== "" ? `: ${outcome.turn.error}` : ".";
  switch (outcome.status) {
    case "error":
      return `${name}'s run ended with an error${detail}`;
    case "aborted":
      return `${name}'s run was stopped${detail}`;
    case "limit":
      return `${name}'s run stopped at its step limit${detail}`;
    case "interrupted":
      return `${name}'s run was interrupted${detail}`;
    default:
      return undefined;
  }
}
