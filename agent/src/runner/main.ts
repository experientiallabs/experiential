/**
 * The headless runner process (bundled as `dist/runner.mjs` from `entry.ts`), executed inside a sandbox, normally as
 * root:
 *
 *   AGENT_GATEWAY_KEY=xpl_... [AGENT_CALLBACK_TOKEN=...] node runner.mjs <runId>
 *     [--session-dir DIR] [--work-dir DIR] [--user NAME] [--platform-tools] [--skill FILE ...]
 *
 * The secrets are read once and deleted from this process's environment. When the runner is
 * root, the model's commands run as the unprivileged account (default `user`) with a minimal
 * environment of their own. `--platform-tools` gives the model the read-only Experiential platform
 * tools for the run's key; they are off by default (see RunnerOptions.platformTools).
 */

import { applyCliEnvironment } from "../cli/environment.js";
import { SANDBOX_EXEC } from "./confine.js";
import { SESSION_DIR, WORK_DIR } from "./protocol.js";
import { confirmLocalTool, loadHostTools } from "./host-tools.js";

/** Where a root runner writes the bundled skills: root-owned and readable by the model's account. */
const SHARED_SKILLS_ROOT = "/usr/local/share/exp-code";
import { accountEnvironment, accountIds, type SandboxAccount } from "./sandbox.js";

interface RunnerArgs {
  runId: string;
  sessionDir: string;
  workDir: string;
  user: string;
  platformTools: boolean;
  desktopHost?: true;
  skillPaths?: string[];
  withoutSkills?: string[];
}

/** Parse the runner's arguments, or return a usage error. */
export function parseRunnerArgs(argv: string[]): RunnerArgs | string {
  const args: RunnerArgs = { runId: "", sessionDir: SESSION_DIR, workDir: WORK_DIR, user: "user", platformTools: false };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index]!;
    const value = argv[index + 1];
    if (arg === "--session-dir" && value !== undefined) ((args.sessionDir = value), (index += 1));
    else if (arg === "--work-dir" && value !== undefined) ((args.workDir = value), (index += 1));
    else if (arg === "--user" && value !== undefined) ((args.user = value), (index += 1));
    else if (arg === "--platform-tools") args.platformTools = true;
    else if (arg === "--desktop-tools" && process.send) args.desktopHost = true;
    else if (arg === "--skill" && value !== undefined && !value.startsWith("-")) {
      (args.skillPaths ??= []).push(value);
      index += 1;
    }
    else if (arg === "--without-skill" && value !== undefined && /^[a-z0-9][a-z0-9-]{0,63}$/.test(value)) {
      (args.withoutSkills ??= []).push(value);
      index += 1;
    }
    else if (args.runId === "" && !arg.startsWith("-")) args.runId = arg;
    else return `unexpected argument: ${arg}`;
  }
  if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/.test(args.runId)) return "usage: runner.mjs <runId> [--session-dir DIR] [--work-dir DIR] [--user NAME] [--platform-tools] [--skill FILE ...] [--without-skill NAME ...]";
  return args;
}

/** Run the runner for this process's arguments and exit with its status. */
export async function main(): Promise<void> {
  const parsed = parseRunnerArgs(process.argv.slice(2));
  if (typeof parsed === "string") {
    console.error(parsed);
    process.exit(2);
  }
  const apiKey = process.env.AGENT_GATEWAY_KEY ?? "";
  const callbackToken = process.env.AGENT_CALLBACK_TOKEN;
  const hostBrowser = process.connected === true && process.env.EXP_CODE_DESKTOP_BROWSER === "1";
  delete process.env.EXP_CODE_DESKTOP_BROWSER;
  delete process.env.AGENT_GATEWAY_KEY;
  delete process.env.AGENT_CALLBACK_TOKEN;
  // A missing key still runs: the gateway's refusal becomes the run's error event and the log
  // closes with run_end, so nobody waits on a silent exit.
  if (apiKey === "") console.error("AGENT_GATEWAY_KEY is empty; model calls will be refused");
  applyCliEnvironment(process.env);
  process.env.PI_CODING_AGENT_DIR = `${parsed.sessionDir}/agent`;
  let account: SandboxAccount | undefined;
  if (process.getuid?.() === 0) {
    const ids = accountIds(parsed.user);
    if (ids === undefined) {
      console.error(`account ${parsed.user} does not exist; refusing to run the model's commands as root`);
      process.exit(2);
    }
    account = { uid: ids.uid, gid: ids.gid, env: accountEnvironment(parsed.user, ids.home) };
  }
  const { runOnce } = await import("./runner.js");
  // The model's tools run as the account and cannot read the private session directory, so the
  // skills live in a root-owned, world-readable place.
  const skillsRoot = account ? SHARED_SKILLS_ROOT : undefined;
  const desktop = parsed.desktopHost ? { localDesktop: true, hostTools: await loadHostTools(), confirmLocalTool } : {};
  const status = await runOnce({
    sessionDir: parsed.sessionDir, workDir: parsed.workDir, runId: parsed.runId, apiKey, callbackToken,
    account, skillsRoot, skillPaths: parsed.skillPaths, withoutSkills: parsed.withoutSkills, platformTools: parsed.platformTools, hostBrowser, ...desktop,
    ...(parsed.desktopHost && process.env.EXP_CODE_PROCESS_LOG ? { processLog: process.env.EXP_CODE_PROCESS_LOG } : {}),
    ...(parsed.desktopHost && process.env.EXP_CODE_CONFINE_SHELL === "1" ? { confineShell: { sandboxExec: process.env.EXP_CODE_SANDBOX_EXEC || SANDBOX_EXEC } } : {}),
  });
  process.exit(status === "error" ? 1 : 0);
}

