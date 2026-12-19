import { spawn } from "node:child_process";
import { scrubSecrets } from "../../../../../src/runner/secret-scrub.js";
import { redact } from "./vault.js";

/** The variables a command keeps from the app's own environment; everything else is left out. */
const KEPT = ["PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP", "SHELL", "EXP_CODE_HOME"];
export const MAX_OUTPUT = 40_000;
export const COMMAND_TIMEOUT_MS = 120_000;

/**
 * Runs one shell command in a bot's folder with some secrets in its environment, and returns its
 * output with every secret value replaced by its name.
 */
export function runWithSecrets(command: string, cwd: string, secrets: ReadonlyArray<{ name: string; value: string }>, signal: AbortSignal,
  base: NodeJS.ProcessEnv = process.env, timeoutMs = COMMAND_TIMEOUT_MS): Promise<string> {
  const env: NodeJS.ProcessEnv = {};
  for (const name of KEPT) if (base[name] !== undefined) env[name] = base[name];
  for (const secret of secrets) env[secret.name] = secret.value;
  return new Promise((resolve, reject) => {
    if (signal.aborted) { reject(new Error("The command was cancelled.")); return; }
    const child = spawn("/bin/sh", ["-c", command], { cwd, env, detached: true, stdio: ["ignore", "pipe", "pipe"] });
    let output = "";
    let truncated = false;
    const take = (chunk: Buffer) => {
      if (output.length >= MAX_OUTPUT) { truncated = true; return; }
      output += chunk.toString("utf8");
    };
    child.stdout.on("data", take);
    child.stderr.on("data", take);
    const kill = () => { try { if (child.pid) process.kill(-child.pid, "SIGKILL"); } catch { /* already gone */ } };
    let reason: string | null = null;
    const timer = setTimeout(() => { reason = `The command ran longer than ${Math.round(timeoutMs / 1000)} seconds and was stopped.`; kill(); }, timeoutMs);
    const abort = () => { reason = "The command was cancelled."; kill(); };
    signal.addEventListener("abort", abort, { once: true });
    child.once("error", (error) => { clearTimeout(timer); signal.removeEventListener("abort", abort); reject(error); });
    child.once("close", (code, killedBy) => {
      clearTimeout(timer);
      signal.removeEventListener("abort", abort);
      // The vault's values in any common spelling, then anything else shaped like a credential.
      const text = scrubSecrets(redact(output.slice(0, MAX_OUTPUT), secrets)).text + (truncated ? "\n[Output truncated]" : "");
      if (reason) { reject(new Error(`${reason}${text ? `\n${text}` : ""}`)); return; }
      resolve(`${text}${text.endsWith("\n") || !text ? "" : "\n"}[exit ${code ?? killedBy}]`);
    });
  });
}
