/**
 * The run protocol between a control plane and the headless runner that executes inside a
 * sandbox. It is also the on-disk format of a run's event log, so every field is a stable
 * contract for whatever reads it.
 *
 * Sandbox layout (all under SESSION_DIR, owned by root and never readable by the agent's own
 * commands, which run as an unprivileged user in WORK_DIR):
 *   session.jsonl               Pi's session file: the transcript, with compaction and branches
 *   runs/<runId>/run.json       RunSpec written by the control plane before the runner starts
 *   runs/<runId>/events.jsonl   RunEvent per line, append-only, seq from 1
 *   runs/<runId>/inbox.jsonl    InboxCommand per line, appended by the control plane
 *   runs/<runId>/status.json    RunStatus, rewritten atomically by the runner
 *   runs/<runId>/runner.json    The runner's own recovery state (restart count, inbox cursor)
 */

import type { ToolPolicy } from "./tool-policy.js";

export type { ToolPolicy };

export const SESSION_DIR = "/opt/agent/session";
export const WORK_DIR = "/home/user/work";
export const RUNNER_PATH = "/opt/agent/runner.mjs";
/** Pi's session file under the session directory: the conversation a host backs up and restores. */
export const SESSION_FILE = "session.jsonl";
/** Bumped whenever the runner bundle or the sandbox layout changes. */
export const RUNNER_PROTOCOL_VERSION = 5;

/** What the control plane asks one run to do. */
export interface RunSpec {
  runId: string;
  sessionId: string;
  /** Catalog slug the agent drives. */
  model: string;
  prompt: string;
  /** Paths (relative to WORK_DIR) the user attached to this message. */
  attachments: string[];
  vision: boolean;
  /** A raw gateway `reasoning_effort`, when the user chose one. */
  reasoningEffort: string | null;
  webSearch: boolean;
  /** OpenAI-compatible gateway base URL (`.../v1`). The key arrives in the env, never here. */
  gatewayBaseUrl: string;
  maxTurns: number;
  /** Epoch ms after which the runner stops itself. */
  deadline: number;
  /** Where the runner reports its end (best effort); bearer in the env. */
  callbackUrl: string | null;
  /**
   * Where the runner pushes batches of events as they are written (best effort, idempotent by
   * seq); bearer in the env. Null or absent means no push. The file log is always written.
   */
  eventsUrl?: string | null;
  /** True when this sandbox was just rebuilt from storage. */
  restored: boolean;
  /**
   * Standing instructions for the whole conversation (a setup guide, for example), or null or
   * absent for none. The runner puts them in their own section of the system prompt on every run,
   * so they hold on every turn and survive compaction. They are system prompt, never a user or
   * assistant message (Pi records system prompt sections in the session file like any other
   * section). The host sends them with every run of the conversation.
   */
  instructions?: string | null;
  /**
   * Rules the person gave the agent, to be followed exactly, or null or absent for none. Unlike
   * `instructions` they sit ahead of the skill list in the system prompt (with the app's addendum),
   * so the agent reads them in full before it decides which skills to load.
   */
  rules?: string | null;
  /**
   * Named agents the run may delegate to with the subagent tool (`agent: "<name>"`), each with its
   * own instructions and model, or null or absent for none. A desktop host sends its teammates
   * here; the runner never reads agent definition files.
   */
  agents?: RunAgent[] | null;
  /**
   * Which tools the run may list and call, and how many calls it may make (`tool-policy.ts`), or
   * null or absent for every tool without a call limit.
   */
  toolPolicy?: ToolPolicy | null;
  /**
   * The models and voice the media tools use when the agent names none (a desktop bot's own media
   * settings), or null or absent to let each tool pick the best listed model. A default the
   * gateway does not list for that kind is ignored, never called.
   */
  media?: RunMediaDefaults | null;
  /**
   * Context the host recalled for this message (relevant memory, for example), or null or absent
   * for none. The runner puts it before the user's message in the model's input, once, so the
   * system prompt stays byte-stable for prompt caching; run_start and the transcript show the
   * user's own prompt only.
   */
  context?: string | null;
  /**
   * Gateway models the run switches to, in order, when its model's request fails with an error the
   * agent retries (overloaded, rate limited or a server error). Null or absent: no backup.
   */
  fallbackModels?: string[] | null;
  /**
   * Refresh the model's prompt cache instead of answering: replay the conversation with a one-token
   * cap and write nothing to the transcript. Absent or false: an ordinary run.
   */
  warm?: boolean | null;
}

/** A host's default media models and speech voice for one run. */
export interface RunMediaDefaults {
  image?: string;
  video?: string;
  speech?: string;
  transcription?: string;
  /** The speech voice (`thalia`, `alloy`, ...). */
  voice?: string;
  /** Image detail when the agent names none, for models that take a quality. */
  imageQuality?: "low" | "medium" | "high";
  /** The run was not started by a person (a trigger or schedule): images and clips are refused. */
  automated?: boolean;
  /** What clips may still spend today, in USD; a clip whose estimate exceeds it is refused before any call. */
  videoBudgetUsd?: number;
  /** The most pictures one reply may make (generated or edited); more are refused before any call. */
  imagesPerReply?: number;
  /** The most clips one reply may make. */
  clipsPerReply?: number;
  /** The image model a picture is made with when the default one fails (the agent named no model). */
  imageBackup?: string;
  /** False leaves out the `speak` tool (the bot's voice notes are off). */
  speak?: boolean;
}

/** One agent a run may delegate to. */
export interface RunAgent {
  name: string;
  /** One line the delegating model reads to choose the agent. */
  description: string;
  /** The gateway model the agent runs on; the default subagent model when absent. */
  model?: string;
  /** The agent's own instructions, added to its system prompt. */
  systemPrompt: string;
  /** Tools of the run this agent may not use (a teammate without its own permission for one). */
  excludeTools?: string[];
}

export type TodoStatus = "pending" | "in_progress" | "completed";

export interface TodoItem {
  content: string;
  status: TodoStatus;
}

export interface AgentFile {
  /** Relative to WORK_DIR. */
  path: string;
  size: number;
}

/**
 * One file a media tool (generate_image, edit_image, speak, transcribe, generate_video) wrote
 * into the working directory, carried on its `tool_end` so a host can render it inline at the
 * tool call. The bytes are never in the event: the host reads `path` the way it reads any other
 * file of the working directory.
 */
export interface ToolMedia {
  kind: "image" | "audio" | "video" | "transcript";
  /** Relative to WORK_DIR (a transcript: the text file holding it). */
  path: string;
  /** The type the bytes were sniffed as (`image/png`, `audio/mpeg`, `video/mp4`, `text/plain`). */
  mimeType: string;
  bytes: number;
  /** The catalog model that produced it. */
  model: string;
  /** Pixel size, when the request named one (`1024x1536`), for the host to reserve the frame. */
  size?: string;
  /** Clip length, when known (video). */
  seconds?: number;
  /** The voice a speech clip was spoken in. */
  voice?: string;
  /** A transcript's text, at most 4,000 characters (the file holds all of it). */
  text?: string;
  /** What the file cost in USD: the gateway's charge, or an estimate from the published price. */
  costUsd?: number;
  /** `costUsd` is estimated from the catalog's published price, not reported by the gateway. */
  costEstimated?: boolean;
  /** Saved where the agent asked (`save_as`): a working file, shown small rather than as the answer. */
  working?: boolean;
  /** An animated GIF's frame count. */
  frames?: number;
}

/** A long media job's progress (a video rendering), carried on its tool's `tool_update`. */
export interface ToolProgress {
  status: "queued" | "in_progress";
  /** Approximate completion, 0 to 100. */
  percent: number;
}

/** One delegated task's settled cost: the named agent it ran as (absent for an unnamed helper) and its model. */
export interface SubagentSpend { agent?: string; model: string; costUsd: number }

/** One question of a multi-question ask. multiple: the user may pick several options. */
export interface RunQuestion {
  question: string;
  options: string[];
  multiple?: boolean;
}

export type RunEndStatus = "complete" | "aborted" | "limit" | "error" | "interrupted";

/** One line of events.jsonl and one pushed event. */
export type RunEvent = { seq: number; ts: number } & RunEventBody;

export type RunEventBody =
  | { type: "run_start"; runId: string; model: string; prompt: string; attachments: string[]; restored: boolean }
  /**
   * A message the user sent while the run was working (steering). requestId echoes the inbox
   * command's, so the host knows the run took it (its acknowledgement).
   */
  | { type: "user_message"; text: string; requestId?: string }
  /** Coalesced assistant text (the runner flushes at most every 100 ms). */
  // endTs: set by a host that archives a compacted log, on an event that merged several
  // consecutive deltas (the last one's time); the runner never writes it.
  | { type: "text"; delta: string; endTs?: number }
  | { type: "thinking"; delta: string; endTs?: number }
  | { type: "tool_start"; id: string; name: string; args: Record<string, unknown> }
  /** The tail of a running tool's output so far (bash), and a media job's progress when it reports one. */
  | { type: "tool_update"; id: string; output: string; progress?: ToolProgress }
  /** media: the files a media tool produced (absent for every other tool and on failure). */
  /** spend: what each delegated task of a `subagent` call cost, by the agent it ran as (absent for every other tool). */
  | { type: "tool_end"; id: string; name: string; isError: boolean; output: string; durationMs: number; media?: ToolMedia[]; spend?: SubagentSpend[] }
  /** The agent's task list, replaced whole on every todo_write. */
  | { type: "todo"; items: TodoItem[] }
  /** A model request failed and is tried again after `delayMs` (attempt of maxAttempts); `reason` is the error. */
  | { type: "retrying"; attempt: number; maxAttempts: number; delayMs: number; reason: string }
  /**
   * The conversation was summarized to make room (compaction). reason: asked for (`manual`), the
   * context neared its window (`threshold`), or a request overflowed it (`overflow`). tokensBefore:
   * the context's size before, when known. `failed` when it did not finish.
   */
  | { type: "compacted"; reason: "manual" | "threshold" | "overflow"; tokensBefore?: number; failed?: boolean }
  /**
   * The agent asked the user something and ended its turn. questions: every question when it
   * asked several at once (question and options then repeat the first); absent for one question.
   */
  | { type: "question"; id: string; question: string; options: string[]; questions?: RunQuestion[] }
  /**
   * One model response finished. costUsd is the credits the gateway charged when it reported
   * them. byok: the call ran on the user's own provider key (bring your own key), which that
   * provider bills directly; byokListUsd is that provider's list price for the call. listUsd is
   * the list price of a call charged below it (free under a promotion or plan, or discounted).
   */
  | {
      type: "turn";
      model: string;
      inputTokens: number;
      cachedInputTokens: number;
      outputTokens: number;
      costUsd: number | null;
      byok?: boolean;
      byokListUsd?: number | null;
      listUsd?: number;
      durationMs: number;
      stopReason: string;
    }
  /**
   * The tools the run declared to the model when it started, in order, each with the size of its
   * definition (name, description and parameter schema as JSON) in characters. `host` marks a
   * tool the host serves (a connector's or a Crew feature's).
   */
  | { type: "tools"; tools: { name: string; chars: number; host?: boolean }[] }
  /** The working directory changed (emitted after tool batches and at the end). */
  | { type: "files"; files: AgentFile[] }
  | { type: "error"; message: string; code?: string }
  | { type: "run_end"; status: RunEndStatus; turns: number; costUsd: number; durationMs: number };

export type RunEventType = RunEventBody["type"];

/**
 * Appended by the control plane to inbox.jsonl. A `requestId` makes the command idempotent: a
 * repeated id is ignored, including across runner restarts.
 */
/** `stalled`: the host stops a turn that made no progress for this many minutes; the run says so before it ends. */
export type InboxCommand = { type: "steer"; text: string; requestId?: string } | { type: "stop"; requestId?: string; stalled?: number };

/** status.json: the run's lifecycle, read by the control plane to decide whether a run is alive. */
export interface RunStatus {
  runId: string;
  state: "running" | RunEndStatus;
  /** Epoch ms of the runner's last heartbeat (every 5 s while running). */
  heartbeatAt: number;
  startedAt: number;
  endedAt: number | null;
  turns: number;
  costUsd: number;
  lastSeq: number;
}

/** Body of one event push: events in seq order, each exactly as written to events.jsonl. */
export interface EventPushBody {
  runId: string;
  events: RunEvent[];
}

/** Parse one events.jsonl line, or null for a torn or foreign line. */
export function parseRunEvent(line: string): RunEvent | null {
  const trimmed = line.trim();
  if (trimmed === "") return null;
  try {
    const value = JSON.parse(trimmed) as Partial<RunEvent>;
    if (typeof value.seq !== "number" || typeof value.ts !== "number" || typeof value.type !== "string") return null;
    return value as RunEvent;
  } catch {
    return null;
  }
}
