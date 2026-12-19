/**
 * Optional confinement of the agent's shell commands on macOS: each command runs under
 * `sandbox-exec` with a profile that refuses file writes outside the chat's folder and the temporary
 * folders. Reads, the network and everything else are unchanged; a command that writes elsewhere (a
 * package cache in the home folder, a global install) fails with "Operation not permitted".
 * Opt-in, and only where `sandbox-exec` exists: a requested confinement that cannot run refuses the
 * command instead of running it unconfined.
 */
import { existsSync, realpathSync } from "node:fs";
import { tmpdir } from "node:os";
import type { BashOperations, BashSpawnContext } from "@earendil-works/pi-coding-agent";

export const SANDBOX_EXEC = "/usr/bin/sandbox-exec";

/** A path as the kernel sees it (macOS reports /var as /private/var), or itself when it does not exist. */
function real(path: string): string {
  try { return realpathSync(path); } catch { return path; }
}

/** An SBPL string literal. */
function literal(path: string): string {
  return `"${path.replaceAll("\\", "\\\\").replaceAll('"', '\\"')}"`;
}

/**
 * The profile: everything is allowed except file writes, which are allowed only inside the chat's
 * folder, the temporary folders, devices, and the files the host names (its process log).
 */
export function confinementProfile(options: { workDir: string; writableFiles?: readonly string[]; tempDirs?: readonly string[] }): string {
  const temps = [...new Set([tmpdir(), "/tmp", "/private/tmp", "/private/var/folders", ...(options.tempDirs ?? [])].map(real))];
  const subpaths = [real(options.workDir), ...temps].map((path) => `(subpath ${literal(path)})`);
  const files = (options.writableFiles ?? []).map((path) => `(literal ${literal(real(path))})`);
  return [
    "(version 1)",
    "(allow default)",
    "(deny file-write*)",
    `(allow file-write* ${[...subpaths, ...files, '(regex #"^/dev/")'].join(" ")})`,
  ].join("\n");
}

/**
 * Rewrites a bash command to run under `sandbox-exec` with the profile. The profile and the command
 * travel as environment variables, so no quoting of either is needed.
 */
export function confinedSpawnHook(profile: string, sandboxExec = SANDBOX_EXEC): (context: BashSpawnContext) => BashSpawnContext {
  return (context) => ({
    ...context,
    command: `exec ${sandboxExec} -p "$EXP_CODE_CONFINE_PROFILE" /bin/bash -c "$EXP_CODE_CONFINED_COMMAND"`,
    env: { ...context.env, EXP_CODE_CONFINE_PROFILE: profile, EXP_CODE_CONFINED_COMMAND: context.command },
  });
}

/** Whether confinement can run here: macOS with `sandbox-exec` (or the given stand-in) present. */
export function confinementAvailable(sandboxExec = SANDBOX_EXEC, platform: NodeJS.Platform = process.platform): boolean {
  return (platform === "darwin" || sandboxExec !== SANDBOX_EXEC) && existsSync(sandboxExec);
}

/** Shell operations that refuse every command, with the reason: used when confinement is on but cannot run. */
export const refusedShell: BashOperations = {
  exec: async () => { throw new Error("Commands are set to stay in the chat's folder, but this computer has no sandbox-exec to enforce it. Turn off \"Keep commands in the chat's folder\" in Settings to run commands."); },
};
