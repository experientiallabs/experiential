import { execFile } from "node:child_process";
import { Worker } from "node:worker_threads";
import type { ScriptSettings } from "./types.js";

/** What a program decided: run the model (with an optional note for it) or not. */
export interface ScriptResult { run: boolean; note?: string; output: string; /** D-041: what the program kept for its next run. */ state?: Record<string, unknown> }
/** D-041: the most a program's kept state may hold, as JSON. */
export const STATE_BYTES = 64 * 1024;

const TOTAL_MS = 120_000;
const SHELL_MS = 60_000;
const OUTPUT = 64_000;

/**
 * The worker's side. The program is the body of an async function with `args`, `shell`, `fetchText`,
 * `log`, `event` (the webhook or app event that started the run, or null) and `state` (an object the
 * program may change; it is kept for the next run) in scope; each tool call goes to the parent, which checks it against the declared list.
 * A worker is not a security boundary: the user approves each program's exact source before it runs.
 */
const WORKER = `
const { parentPort, workerData } = require("node:worker_threads");
let next = 0; const waiting = new Map();
parentPort.on("message", (m) => { const w = waiting.get(m.id); if (!w) return; waiting.delete(m.id); m.ok ? w.resolve(m.value) : w.reject(new Error(m.error)); });
const call = (tool, input) => new Promise((resolve, reject) => { const id = ++next; waiting.set(id, { resolve, reject }); parentPort.postMessage({ type: "call", id, tool, input }); });
const log = (...items) => parentPort.postMessage({ type: "log", text: items.map((i) => typeof i === "string" ? i : JSON.stringify(i)).join(" ") });
const shell = (command) => call("shell", String(command));
const fetchText = (url) => call("fetch", String(url));
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const state = workerData.state && typeof workerData.state === "object" ? workerData.state : {};
new AsyncFunction("args", "shell", "fetchText", "log", "event", "state", workerData.source)(Object.freeze({ ...workerData.args }), shell, fetchText, log, workerData.event ?? null, state)
  .then((value) => parentPort.postMessage({ type: "done", value: value === undefined ? null : JSON.parse(JSON.stringify(value)), state: JSON.parse(JSON.stringify(state)) }),
    (error) => parentPort.postMessage({ type: "failed", error: String(error && error.message || error) }));
`;

function runShell(command: string, cwd: string): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((resolve) => {
    execFile("/bin/sh", ["-c", command], { cwd, timeout: SHELL_MS, maxBuffer: 1_000_000, env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: process.env.HOME ?? cwd, LANG: process.env.LANG ?? "C.UTF-8" } },
      (error, stdout, stderr) => resolve({ code: error ? (typeof error.code === "number" ? error.code : 1) : 0, stdout: String(stdout).slice(0, 200_000), stderr: String(stderr).slice(0, 20_000) }));
  });
}
async function runFetch(url: string): Promise<{ status: number; text: string }> {
  const parsed = new URL(url);
  if (!/^https?:$/.test(parsed.protocol)) throw new Error("fetchText reads http and https addresses only.");
  const response = await fetch(parsed, { signal: AbortSignal.timeout(20_000), redirect: "follow" });
  return { status: response.status, text: (await response.text()).slice(0, 1_000_000) };
}

/** Normalizes what a program returned: false/null skip the model; true or text run it. */
export function decision(value: unknown): { run: boolean; note?: string } {
  if (value === null || value === undefined || value === false) return { run: false };
  if (value === true) return { run: true };
  if (typeof value === "string") return value.trim() ? { run: true, note: value.trim().slice(0, 8000) } : { run: false };
  if (typeof value === "object" && "run" in value) {
    const { run, note } = value as { run: unknown; note?: unknown };
    return { run: run === true, ...(typeof note === "string" && note.trim() ? { note: note.trim().slice(0, 8000) } : {}) };
  }
  return { run: true, note: JSON.stringify(value).slice(0, 8000) };
}

/** Runs a routine's program in a worker with the tools it declared, in the bot's folder. */
export function runScript(script: ScriptSettings, cwd: string, signal?: AbortSignal, input: { event?: string | null; state?: Record<string, unknown> } = {}): Promise<ScriptResult> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(WORKER, { eval: true, workerData: { source: script.source, args: script.args, event: input.event ?? null, state: input.state ?? {} }, env: {}, resourceLimits: { maxOldGenerationSizeMb: 128 } });
    let output = "";
    const append = (text: string) => { output = `${output}${text}\n`.slice(-OUTPUT); };
    const finish = (action: () => void) => { clearTimeout(timer); signal?.removeEventListener("abort", abort); void worker.terminate(); action(); };
    const timer = setTimeout(() => finish(() => reject(new Error("The program ran longer than two minutes."))), TOTAL_MS);
    const abort = () => finish(() => reject(new Error("The program was stopped.")));
    signal?.addEventListener("abort", abort, { once: true });
    worker.on("message", (message: { type: string; id?: number; tool?: string; input?: string; text?: string; value?: unknown; error?: string; state?: Record<string, unknown> }) => {
      if (message.type === "log") append(message.text ?? "");
      else if (message.type === "done") {
        const kept = message.state && JSON.stringify(message.state).length <= STATE_BYTES ? message.state : undefined;
        if (message.state && !kept) { finish(() => reject(new Error("The program kept more than 64 KB of state."))); return; }
        finish(() => resolve({ ...decision(message.value), output: output.trim(), ...(kept ? { state: kept } : {}) }));
      }
      else if (message.type === "failed") finish(() => reject(new Error(`The program failed: ${message.error}`)));
      else if (message.type === "call") {
        const reply = (ok: boolean, value: unknown) => worker.postMessage(ok ? { id: message.id, ok, value } : { id: message.id, ok, error: String(value) });
        if (!script.tools.includes(message.tool as "shell" | "fetch")) { reply(false, `This program did not declare ${message.tool}.`); return; }
        const work = message.tool === "shell" ? runShell(message.input ?? "", cwd) : runFetch(message.input ?? "");
        work.then((value) => { append(`$ ${message.tool} ${String(message.input).slice(0, 200)}`); reply(true, value); }, (error: Error) => reply(false, error.message));
      }
    });
    worker.on("error", (error) => finish(() => reject(new Error(`The program failed: ${error.message}`))));
  });
}
