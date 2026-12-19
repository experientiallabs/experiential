/**
 * `exp-code cron install` / `uninstall`: a per-user background agent that runs `exp-code cron tick`
 * once a minute, so crons also run when no exp-code is open. Nothing is installed unless you run
 * the command, and `uninstall` removes it again.
 *
 * - macOS: a launchd agent, `~/Library/LaunchAgents/<label>.plist`, loaded with
 *   `launchctl bootstrap gui/<uid>` (it runs while you are logged in; launchd runs it once after a
 *   sleep for the minutes it missed).
 * - Linux: a systemd user service and timer, `~/.config/systemd/user/exp-code-cron.{service,timer}`,
 *   enabled with `systemctl --user enable --now`.
 *
 * The agent runs this exp-code's Node and script by absolute path, with exp-code's home and its
 * gateway settings from the environment you install from. It never writes a key into the file:
 * it uses the login `exp-code login` saved, so a key that is only in your shell's environment
 * (EXP_API_KEY) is not seen by it. Its output goes to `<EXP_CODE_HOME>/crons/agent.log`.
 */

import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

/** Environment variables the background agent keeps from the installing shell (none is a key). */
export const AGENT_ENV_KEEP: readonly string[] = ["EXP_CODE_HOME", "EXP_CODE_GATEWAY", "EXP_CODE_BASE_URL", "EXP_CODE_MODEL", "EXP_CODE_WIRE", "EXP_PLATFORM_URL"];

/** Runs a system command; tests replace it. */
export type Exec = (command: string, args: string[]) => Promise<{ code: number; stdout: string; stderr: string }>;

export const realExec: Exec = (command, args) =>
  new Promise((resolve) => {
    execFile(command, args, { timeout: 30_000 }, (error, stdout, stderr) => {
      const code = error === null ? 0 : typeof (error as { code?: unknown }).code === "number" ? ((error as { code: number }).code) : 1;
      resolve({ code, stdout: String(stdout), stderr: String(stderr) });
    });
  });

export interface InstallContext {
  env: NodeJS.ProcessEnv;
  /** exp-code's home. */
  home: string;
  /** The user's home directory (where LaunchAgents and systemd user units live). */
  userHome?: string;
  platform?: NodeJS.Platform;
  /** Node and the exp-code script the agent runs. */
  node?: string;
  script?: string;
  uid?: number;
  exec?: Exec;
}

/** The CLI script of this build (dist/cli.js). */
export function cliScriptPath(): string {
  return fileURLToPath(new URL("../cli.js", import.meta.url));
}

/** The agent's name: one per exp-code home, so two homes never share one agent. */
export function agentLabel(env: NodeJS.ProcessEnv): string {
  const home = env.EXP_CODE_HOME?.trim();
  return home ? `ai.experiential.exp-code.cron.${createHash("sha256").update(home).digest("hex").slice(0, 8)}` : "ai.experiential.exp-code.cron";
}

function xml(text: string): string {
  return text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
}

function keptEnv(env: NodeJS.ProcessEnv): Record<string, string> {
  const kept: Record<string, string> = { PATH: env.PATH ?? "/usr/bin:/bin:/usr/sbin:/sbin" };
  for (const name of AGENT_ENV_KEEP) if (env[name]) kept[name] = env[name]!;
  return kept;
}

/** The launchd property list of the agent. */
export function launchdPlist(label: string, node: string, script: string, env: Record<string, string>, logPath: string): string {
  const environment = Object.entries(env)
    .map(([name, value]) => `      <key>${xml(name)}</key>\n      <string>${xml(value)}</string>`)
    .join("\n");
  return `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
  <dict>
    <key>Label</key>
    <string>${xml(label)}</string>
    <key>ProgramArguments</key>
    <array>
      <string>${xml(node)}</string>
      <string>${xml(script)}</string>
      <string>cron</string>
      <string>tick</string>
    </array>
    <key>EnvironmentVariables</key>
    <dict>
${environment}
    </dict>
    <key>StartInterval</key>
    <integer>60</integer>
    <key>RunAtLoad</key>
    <true/>
    <key>ProcessType</key>
    <string>Background</string>
    <key>StandardOutPath</key>
    <string>${xml(logPath)}</string>
    <key>StandardErrorPath</key>
    <string>${xml(logPath)}</string>
  </dict>
</plist>
`;
}

function systemdQuote(value: string): string {
  return `"${value.replaceAll("\\", "\\\\").replaceAll('"', '\\"').replaceAll("%", "%%")}"`;
}

/** The systemd user service and timer of the agent. */
export function systemdUnits(node: string, script: string, env: Record<string, string>, logPath: string): { service: string; timer: string } {
  const environment = Object.entries(env)
    .map(([name, value]) => `Environment=${systemdQuote(`${name}=${value}`)}`)
    .join("\n");
  const service = `[Unit]
Description=exp-code crons (runs due scheduled prompts)

[Service]
Type=oneshot
ExecStart=${systemdQuote(node)} ${systemdQuote(script)} cron tick
${environment}
StandardOutput=append:${logPath}
StandardError=append:${logPath}
`;
  const timer = `[Unit]
Description=Run exp-code crons every minute

[Timer]
OnBootSec=1min
OnUnitActiveSec=1min
AccuracySec=10s
Persistent=true

[Install]
WantedBy=timers.target
`;
  return { service, timer };
}

/** Where the agent's files go on this system. */
export function agentFiles(context: InstallContext): { kind: "launchd" | "systemd"; files: string[] } | undefined {
  const userHome = context.userHome ?? homedir();
  switch (context.platform ?? process.platform) {
    case "darwin":
      return { kind: "launchd", files: [join(userHome, "Library", "LaunchAgents", `${agentLabel(context.env)}.plist`)] };
    case "linux": {
      const dir = join(context.env.XDG_CONFIG_HOME?.trim() || join(userHome, ".config"), "systemd", "user");
      const name = agentLabel(context.env) === "ai.experiential.exp-code.cron" ? "exp-code-cron" : `exp-code-cron-${agentLabel(context.env).split(".").pop()}`;
      return { kind: "systemd", files: [join(dir, `${name}.service`), join(dir, `${name}.timer`)] };
    }
    default:
      return undefined;
  }
}

/** Install and start the agent. Returns lines to print, or throws with what went wrong. */
export async function installAgent(context: InstallContext): Promise<string[]> {
  const where = agentFiles(context);
  if (where === undefined) throw new Error("exp-code cron install supports macOS (launchd) and Linux (systemd --user). Elsewhere, crons run while an exp-code terminal UI is open, or run `exp-code cron tick` from your own scheduler.");
  const exec = context.exec ?? realExec;
  const node = context.node ?? process.execPath;
  const script = context.script ?? cliScriptPath();
  const logPath = join(context.home, "crons", "agent.log");
  mkdirSync(join(context.home, "crons"), { recursive: true, mode: 0o700 });
  const env = keptEnv(context.env);
  if (where.kind === "launchd") {
    const [plist] = where.files as [string];
    const label = agentLabel(context.env);
    const domain = `gui/${context.uid ?? process.getuid?.() ?? 0}`;
    mkdirSync(join(plist, ".."), { recursive: true });
    // Replace an earlier install (another Node or script path) rather than failing on it.
    await exec("launchctl", ["bootout", `${domain}/${label}`]);
    writeFileSync(plist, launchdPlist(label, node, script, env, logPath), { mode: 0o644 });
    const loaded = await exec("launchctl", ["bootstrap", domain, plist]);
    if (loaded.code !== 0) throw new Error(`launchctl bootstrap failed: ${(loaded.stderr || loaded.stdout).trim()}`);
    return [`Installed ${label}: launchd runs \`exp-code cron tick\` every minute while you are logged in.`, `Agent file: ${plist}`, `Its output: ${logPath}`, "Remove it with: exp-code cron uninstall"];
  }
  const [service, timer] = where.files as [string, string];
  const units = systemdUnits(node, script, env, logPath);
  mkdirSync(join(service, ".."), { recursive: true });
  writeFileSync(service, units.service);
  writeFileSync(timer, units.timer);
  const timerName = timer.split("/").pop()!;
  for (const args of [["--user", "daemon-reload"], ["--user", "enable", "--now", timerName]]) {
    const result = await exec("systemctl", args);
    if (result.code !== 0) throw new Error(`systemctl ${args.join(" ")} failed: ${(result.stderr || result.stdout).trim()}`);
  }
  return [`Installed ${timerName}: systemd runs \`exp-code cron tick\` every minute.`, `Units: ${service}, ${timer}`, `Its output: ${logPath}`, "Remove it with: exp-code cron uninstall"];
}

/** Stop and remove the agent. Returns lines to print. */
export async function uninstallAgent(context: InstallContext): Promise<string[]> {
  const where = agentFiles(context);
  if (where === undefined) return ["Nothing to uninstall: exp-code cron install is not supported on this system."];
  const exec = context.exec ?? realExec;
  if (where.kind === "launchd") {
    const [plist] = where.files as [string];
    await exec("launchctl", ["bootout", `gui/${context.uid ?? process.getuid?.() ?? 0}/${agentLabel(context.env)}`]);
    rmSync(plist, { force: true });
    return [`Removed the background agent (${plist}). Crons now run only while an exp-code terminal UI is open.`];
  }
  const [service, timer] = where.files as [string, string];
  await exec("systemctl", ["--user", "disable", "--now", timer.split("/").pop()!]);
  rmSync(service, { force: true });
  rmSync(timer, { force: true });
  await exec("systemctl", ["--user", "daemon-reload"]);
  return [`Removed the background agent (${timer}). Crons now run only while an exp-code terminal UI is open.`];
}
