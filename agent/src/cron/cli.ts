/**
 * `exp-code cron ...` from the shell: the command table (command.ts) with the real gateway, the
 * saved login and the system's background agent.
 */

import { join } from "node:path";
import { readCredentials } from "../auth/credentials.js";
import { expCodeHome } from "../cli/environment.js";
import { resolveGateway } from "../gateway/config.js";
import { parseWireApi } from "../gateway/models.js";
import { executeCronCommand } from "./command.js";
import type { CronRunDeps } from "./runner.js";
import { createCronSession } from "./session.js";
import { CronStore } from "./store.js";

/** The crons of an exp-code home. */
export function cronStore(env: NodeJS.ProcessEnv): CronStore {
  return new CronStore({ dir: join(expCodeHome(env), "crons") });
}

/** What running crons needs: the gateway from the environment or the saved login. */
export async function cronRunDeps(env: NodeJS.ProcessEnv, store: CronStore): Promise<CronRunDeps> {
  const home = expCodeHome(env);
  const resolution = resolveGateway(env, await readCredentials(env));
  const gateway = resolution.config;
  if (gateway === null) throw new Error(resolution.problem ?? "No gateway key. Run exp-code login.");
  const wire = parseWireApi(env.EXP_CODE_WIRE);
  return { store, createSession: (job, sessionDir) => createCronSession(job, sessionDir, { home, env, gateway, ...(wire === undefined ? {} : { wire }) }) };
}

/** Run `exp-code cron <args>`; returns the exit code. */
export async function runCronCommand(args: string[], env: NodeJS.ProcessEnv): Promise<number> {
  const store = cronStore(env);
  const words = args.length === 0 ? ["help"] : args;
  return executeCronCommand(words, {
    store,
    cwd: process.cwd(),
    // Errors (command.ts prefixes them) go to stderr.
    out: (line) => (line.startsWith("exp-code cron:") ? process.stderr : process.stdout).write(`${line}\n`),
    runDeps: () => cronRunDeps(env, store),
    install: { env, home: expCodeHome(env) }
  });
}
