/**
 * Turns a run's tool calls into workflow steps: which calls are steps, which only read, and which
 * are setup noise. Pure; the renderer uses it for the live step list, main for the draft.
 */
import type { RunEvent } from "../../../shared.js";
import { isReadTool, oneLine, stepLine } from "./format.js";
import { COMPUTER_ACTION_TOOLS, EDIT_TOOL, LIMITS, RUN_TOOL, type ComputerActionTool, type Step, type Value } from "./types.js";

/** One tool call of a turn, as it stands. */
export interface ToolCall { id: string; name: string; args: Record<string, unknown>; output: string; done: boolean; error: boolean }

export function toolCalls(events: readonly RunEvent[]): ToolCall[] {
  const calls = new Map<string, ToolCall>();
  for (const event of events) {
    if (event.type === "tool_start") calls.set(event.id, { id: event.id, name: event.name, args: event.args ?? {}, output: "", done: false, error: false });
    else if (event.type === "tool_update") { const call = calls.get(event.id); if (call) call.output = event.output; }
    else if (event.type === "tool_end") { const call = calls.get(event.id); if (call) Object.assign(call, { output: event.output, done: true, error: event.isError }); }
  }
  return [...calls.values()];
}

/** A step without its id yet (the draft numbers them). */
export type LooseStep = Step extends infer S ? S extends Step ? Omit<S, "id"> & { id?: string } : never : never;
export interface Classified { step: LooseStep; read: boolean }

/** Exploration of the bot's own folder: never a step. */
const QUIET_TOOLS = new Set(["read", "grep", "find", "ls", "todo_write", "ask_user", "web_search", RUN_TOOL, EDIT_TOOL,
  // Looking at the screen and picking a computer: a computer step looks again itself before each action.
  "computer_screenshot", "computer_view_frame", "computer_select", "computer_request_access"]);
const isComputerAction = (name: string): name is ComputerActionTool => (COMPUTER_ACTION_TOOLS as readonly string[]).includes(name);
const MEDIA = new Map([["generate_image", "Make an image"], ["edit_image", "Edit an image"], ["speak", "Make a voice clip"], ["transcribe", "Transcribe a recording"], ["generate_video", "Make a video"]]);
const NOISE = /^(?:cd|pwd|echo|export|set|true|clear|sleep|source|\.)(?:\s|$)/;
const READ_COMMANDS = /^(?:ls|cat|head|tail|grep|rg|find|wc|which|tree|stat|file|du|df|env|printenv|date|whoami|uname|less|more|jq|sort|uniq|diff|type|command)(?:\s|$)/;
const READ_GIT = /^git\s+(?:status|log|diff|show|branch|remote|rev-parse|ls-files|blame)(?:\s|$)/;
const FETCH = /^(?:curl|wget)\s/;
const SENDS = /\s(?:-X\s*(?!GET)\w+|-d\b|--data\S*|-F\b|--form\b|-T\b|--upload-file\b|-O\b|-o\b|--output\b)/;

const APP_NAMES: Record<string, string> = { github: "GitHub", slack: "Slack", experiential: "Experiential", gmail: "Gmail", linear: "Linear", notion: "Notion", google: "Google" };
/** The app a connector tool belongs to, from its prefix. */
export function appOf(tool: string): string {
  const prefix = tool.split("_")[0] ?? tool;
  return APP_NAMES[prefix] ?? prefix.charAt(0).toUpperCase() + prefix.slice(1);
}

/** Parts of a shell command, split on `&&`, `||`, `;` and newlines (quotes are not parsed). */
const parts = (command: string) => command.split(/&&|\|\||;|\n/).map((part) => part.trim()).filter(Boolean);
function shellRead(command: string): boolean {
  return parts(command).every((part) => {
    const first = part.split("|")[0]!.trim();
    return NOISE.test(first) || READ_COMMANDS.test(first) || READ_GIT.test(first) || (FETCH.test(first) && !SENDS.test(` ${first}`));
  });
}
const shellNoise = (command: string) => parts(command).every((part) => NOISE.test(part));
const str = (value: unknown) => typeof value === "string" ? value : "";

/** The step one finished tool call makes, or null when it is not a step (a read of the bot's folder, setup, a failed try). */
export function classify(call: ToolCall): Classified | null {
  const { name, args } = call;
  if (QUIET_TOOLS.has(name)) return null;
  const labelled = (step: LooseStep, read: boolean): Classified => ({ step: { ...step, label: step.label || stepLine({ ...step, id: "s1" } as Step) }, read });
  switch (name) {
    case "bash": {
      const command = str(args.command).trim();
      if (!command || shellNoise(command)) return null;
      return labelled({ kind: "shell", label: "", command }, shellRead(command));
    }
    case "write": return labelled({ kind: "file", label: "", path: str(args.path), content: str(args.content) }, false);
    case "edit": {
      const path = str(args.path);
      const edits = Array.isArray(args.edits) ? args.edits as { oldText?: unknown; newText?: unknown }[] : [];
      const detail = edits.map((edit) => `Replace:\n${str(edit.oldText)}\nWith:\n${str(edit.newText)}`).join("\n\n");
      return labelled({ kind: "ai", label: `Edit ${path.split(/[\\/]/).pop() || path}`, judgement: true, instruction: `Make this change to ${path}.\n\n${detail}`.slice(0, 8_000) }, false);
    }
    case "web_fetch": {
      const url = str(args.url);
      return url ? labelled({ kind: "browser", label: "", url }, true) : null;
    }
    case "host_browser": {
      const action = str(args.action);
      if ((action === "navigate" || action === "new_tab") && str(args.url)) return labelled({ kind: "browser", label: "", url: str(args.url) }, true);
      if (action === "click" || action === "fill" || action === "press") {
        const what = action === "fill" ? `fill a field with "${oneLine(str(args.text), 60)}"` : action === "press" ? `press ${str(args.key)}` : "click the same control";
        return labelled({ kind: "ai", label: `In the browser, ${what}`, judgement: true, instruction: `In the browser, ${what} as before.` }, false);
      }
      return null;
    }
    case "request_hand_off": {
      const reason = oneLine(str(args.reason), 200);
      return labelled({ kind: "ai", label: "Hand the screen to you", judgement: true, instruction: `Ask the user to take the screen with request_hand_off${reason ? `: ${reason}` : ""}.` }, false);
    }
    case "subagent": {
      const tasks = (Array.isArray(args.tasks) ? args.tasks as Record<string, unknown>[] : [])
        .map((task) => ({ bot: str(task.agent) || str(task.name) || "a teammate", task: str(task.task).slice(0, 8_000) }))
        .filter((task) => task.task).slice(0, 8);
      return tasks.length ? labelled({ kind: "delegate", label: "", judgement: true, tasks }, false) : null;
    }
    default: {
      if (isComputerAction(name)) {
        const values: Record<string, Value> = {};
        for (const [key, value] of Object.entries(args)) values[key] = typeof value === "string" ? value : JSON.stringify(value);
        return labelled({ kind: "computer", label: "", actions: [{ tool: name, args: values }] }, false);
      }
      const media = MEDIA.get(name);
      if (media) {
        const prompt = str(args.prompt) || str(args.text) || str(args.path);
        return labelled({ kind: "ai", label: media, judgement: true, instruction: `${media}${prompt ? `: ${prompt}` : ""}`.slice(0, 8_000) }, false);
      }
      const app = appOf(name);
      const values: Record<string, string> = {};
      for (const [key, value] of Object.entries(args)) values[key] = typeof value === "string" ? value : JSON.stringify(value);
      return labelled({ kind: "app", label: "", app, tool: name, args: values }, isReadTool(name.replace(/^(github|slack)_/, "")));
    }
  }
}

/** The calls of a run that are steps, in order, with failed tries folded into the step that worked. */
export function runSteps(calls: readonly ToolCall[]): { call: ToolCall; classified: Classified; tries: number }[] {
  const result: { call: ToolCall; classified: Classified; tries: number }[] = [];
  let failedTries = new Map<string, number>();
  for (const call of calls) {
    const classified = classify(call);
    if (!classified) continue;
    const key = `${call.name}:${call.name === "bash" ? str(call.args.command).trim().split(/\s+/)[0] : ""}`;
    if (call.done && call.error) { failedTries.set(key, (failedTries.get(key) ?? 0) + 1); continue; }
    const previous = result.at(-1);
    // Desktop actions in a row make one computer step, up to its action limit.
    if (classified.step.kind === "computer" && previous?.classified.step.kind === "computer" && previous.classified.step.actions.length < LIMITS.computerActions) {
      const actions = [...previous.classified.step.actions, ...classified.step.actions];
      const label = stepLine({ id: "s1", kind: "computer", label: "", actions });
      result[result.length - 1] = { ...previous, classified: { ...previous.classified, step: { ...previous.classified.step, label, actions } }, tries: previous.tries + (failedTries.get(key) ?? 0) };
    } else result.push({ call, classified, tries: 1 + (failedTries.get(key) ?? 0) });
    failedTries = new Map([...failedTries].filter(([other]) => other !== key));
  }
  return result;
}

/** Steps that change something; a run is worth saving at two. */
export const WORTH_SAVING = 2;
export function actionCount(steps: readonly { classified: Classified }[]): number {
  return steps.filter((item) => !item.classified.read).length;
}
