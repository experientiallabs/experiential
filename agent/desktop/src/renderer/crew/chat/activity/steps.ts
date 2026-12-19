import type { RunEvent } from "../../../../shared.js";
import { t } from "../../locales/use-locale.js";
import { shortPath, toolPhrase } from "../../tool-phrase.js";

export { shortPath };

/**
 * Pure helpers behind a turn's activity: friendly step names, the live phrase, elapsed time,
 * files changed and the split of the bot's text into progress messages and the reply.
 */

/** Tools another part of the message shows on its own (plan card, hand-offs, questions). */
export const OWN_CARD_TOOLS = new Set(["todo_write", "subagent", "ask_user"]);

export type StepStatus = "running" | "completed" | "failed" | "no_result";

export interface Step {
  id: string;
  tool: string;
  args: Record<string, unknown>;
  output: string;
  status: StepStatus;
  /** The friendly name: "Ran a command", "Read src/app.ts". */
  label: string;
  /** A short target to show beside the name (the command, for a shell step). */
  detail: string | null;
  startedAt: number;
  durationMs: number | null;
}

/** Locale keys of each step status. */
export const STATUS_WORDS: Record<StepStatus, string> = { running: "chatui.status.running", completed: "chatui.status.completed", failed: "chatui.status.failed", no_result: "chatui.status.noResult" };

function text(args: Record<string, unknown>, ...keys: string[]): string | null {
  for (const key of keys) {
    const value = args[key];
    if (typeof value === "string" && value.trim()) return value.trim();
  }
  return null;
}

function clip(value: string, max = 48): string {
  const line = value.replace(/\s+/g, " ").trim();
  return line.length <= max ? line : `${line.slice(0, max - 1)}…`;
}

/** The friendly name of a finished (or failed) step. */
export function stepLabel(tool: string, args: Record<string, unknown>, running = false): string {
  return toolPhrase(t, tool, args, running ? "now" : "past");
}

/** What the bot is doing right now, for the presence line: "Writing notes.md". */
export function livePhrase(tool: { name: string; args: Record<string, unknown> } | undefined, writing = false): string {
  if (tool) return toolPhrase(t, tool.name, tool.args, "now");
  return writing ? t("chatui.step.writingReply") : t("chatui.step.thinking");
}

/** The target worth showing beside a step's name (a shell command). */
export function stepDetail(tool: string, args: Record<string, unknown>): string | null {
  if (tool === "bash") { const command = text(args, "command"); return command ? clip(command, 64) : null; }
  return null;
}

/** Every tool step of a turn, in the order they started, minus tools shown elsewhere. */
export function turnSteps(events: readonly RunEvent[], running: boolean, hidden: ReadonlySet<string> = new Set()): Step[] {
  const steps = new Map<string, Step>();
  for (const event of events) {
    if (event.type === "tool_start") {
      if (OWN_CARD_TOOLS.has(event.name) || hidden.has(event.name)) continue;
      steps.set(event.id, { id: event.id, tool: event.name, args: event.args, output: "", status: "running", label: stepLabel(event.name, event.args, true),
        detail: stepDetail(event.name, event.args), startedAt: event.ts, durationMs: null });
    }
    if (event.type === "tool_update") { const step = steps.get(event.id); if (step) step.output = event.output; }
    if (event.type === "tool_end") {
      const step = steps.get(event.id);
      if (step) Object.assign(step, { output: event.output, status: event.isError ? "failed" : "completed", durationMs: event.durationMs, label: stepLabel(step.tool, step.args) });
    }
  }
  const list = [...steps.values()];
  if (!running) for (const step of list) if (step.status === "running") Object.assign(step, { status: "no_result", label: stepLabel(step.tool, step.args) });
  return list;
}

/** The step running now, if any (the last one started and not finished). */
export function currentStep(steps: readonly Step[]): Step | undefined {
  return steps.findLast((step) => step.status === "running");
}

const FILE_TOOLS = new Set(["write", "edit"]);
/** Distinct files the turn wrote or edited successfully. */
export function filesChanged(steps: readonly Step[]): string[] {
  const paths = new Set<string>();
  for (const step of steps) {
    if (!FILE_TOOLS.has(step.tool) || step.status !== "completed") continue;
    const path = text(step.args, "path", "file_path");
    if (path) paths.add(path);
  }
  return [...paths];
}

/** Elapsed time in short plain words: "8s", "2m 5s", "1h 4m". */
export function formatElapsed(ms: number): string {
  const seconds = Math.max(0, Math.round(ms / 1000));
  if (seconds < 60) return t("chatui.time.s", { s: seconds });
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return seconds % 60 === 0 ? t("chatui.time.m", { m: minutes }) : t("chatui.time.ms", { m: minutes, s: seconds % 60 });
  const hours = Math.floor(minutes / 60);
  return minutes % 60 === 0 ? t("chatui.time.h", { h: hours }) : t("chatui.time.hm", { h: hours, m: minutes % 60 });
}

/** How long the turn worked: run start to run end (or to its latest event while running). */
export function turnElapsed(events: readonly RunEvent[]): number {
  const start = events.find((event) => event.type === "run_start") ?? events[0];
  const end = events.findLast((event) => event.type === "run_end") ?? events.at(-1);
  return start && end ? Math.max(0, end.ts - start.ts) : 0;
}

/**
 * The bot's text split at its tool calls. Text written before a later tool call is a progress
 * message; the text after the last tool call is the reply (still streaming while running).
 */
export function narration(events: readonly RunEvent[]): { progress: string[]; reply: string } {
  const segments: string[] = [""];
  let boundary = false;
  for (const event of events) {
    if (event.type === "text") {
      // Text from separate model calls reads as separate paragraphs.
      segments[segments.length - 1] += boundary && segments.at(-1)!.trim() ? `\n\n${event.delta}` : event.delta;
      boundary = false;
    } else if (event.type === "tool_start" && segments.at(-1)!.trim() !== "") segments.push("");
    else if (event.type === "turn") boundary = true;
  }
  const reply = segments.pop() ?? "";
  return { progress: segments.map((segment) => segment.trim()).filter(Boolean), reply };
}

/** The last lines of a tool's output, at most `max` characters. */
export function outputTail(output: string, max = 600): string {
  const trimmed = output.replace(/\s+$/, "");
  return trimmed.length <= max ? trimmed : `…${trimmed.slice(-max)}`;
}
