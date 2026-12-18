import { execFile } from "node:child_process";
import { access, constants } from "node:fs/promises";
import { delimiter, join } from "node:path";
import { APPLE_CONTAINER_PATHS, appleLifecycleArguments, parseAppleInspect } from "./apple-container.js";

/** A container runtime already installed on this computer. Crew installs nothing and uses no hosted service. */
export interface SandboxRuntime { name: "docker" | "podman" | "container"; path: string; version: string }
export type SandboxState = "missing" | "stopped" | "running";
export interface SandboxStatus { runtime: SandboxRuntime | null; state: SandboxState; name: string; image: string; folder: string | null; problem?: string }

/** Runs a program with arguments (never through a shell) and returns its output. Injected for tests. */
export type Exec = (file: string, args: string[], options: { signal?: AbortSignal; timeoutMs: number }) => Promise<{ code: number; stdout: string; stderr: string }>;

export const execProgram: Exec = (file, args, { signal, timeoutMs }) => new Promise((resolve, reject) => {
  execFile(file, args, { signal, timeout: timeoutMs, maxBuffer: 4 * 1024 * 1024 }, (error, stdout, stderr) => {
    if (signal?.aborted) { reject(new Error("Stopped.")); return; }
    const code = error ? typeof (error as { code?: unknown }).code === "number" ? (error as { code: number }).code : -1 : 0;
    if (error && code === -1 && !stdout && !stderr) { reject(error); return; }
    resolve({ code, stdout: String(stdout), stderr: String(stderr) });
  });
});

/** The image a new sandbox starts from: a small Debian, pulled by the user's own runtime on first use. */
export const SANDBOX_IMAGE = "debian:stable-slim";
const SEARCH = ["/usr/local/bin", "/opt/homebrew/bin", "/usr/bin", "/Applications/Docker.app/Contents/Resources/bin"];
const MAX_OUTPUT = 30_000;

/** A sandbox's container name: stable per bot, and never a name a person would pick. */
export const sandboxName = (botId: string) => `exp-crew-${botId.replace(/[^a-z0-9]/gi, "").slice(0, 12).toLowerCase()}`;
/** The one container every bot uses when private desktops are shared. */
export const SHARED_SANDBOX = "exp-crew-shared";

/** Per bot (the default: one container each) or shared (one container for every bot). */
export type SandboxIsolation = "per-bot" | "shared";
let isolation: SandboxIsolation = "per-bot";
/** Set by the private desktop feature from its settings; every `LocalSandboxes` follows it. */
export function setSandboxIsolation(next: SandboxIsolation): void { isolation = next; }
export const sandboxIsolation = (): SandboxIsolation => isolation;
/** The container a bot's commands and desktop run in, under the current isolation. */
export const containerFor = (botId: string): string => isolation === "shared" ? SHARED_SANDBOX : sandboxName(botId);

/**
 * One isolated Linux container per bot, run by Docker or Podman if the user has one. The bot's own
 * folder is the only part of this Mac it can see (mounted at /work); nothing else is shared.
 */
export class LocalSandboxes {
  private runtime: Promise<SandboxRuntime | null> | null = null;
  constructor(private readonly exec: Exec = execProgram, private readonly env: NodeJS.ProcessEnv = process.env, private readonly image = SANDBOX_IMAGE,
    private readonly applePaths: readonly string[] = APPLE_CONTAINER_PATHS) {}

  /** Finds a working runtime: installed and its engine answering. Cached until `refresh`. */
  detect(): Promise<SandboxRuntime | null> {
    return this.runtime ??= this.find();
  }
  refresh(): void { this.runtime = null; }

  private async find(): Promise<SandboxRuntime | null> {
    const folders = [...(this.env.PATH ?? "").split(delimiter).filter(Boolean), ...SEARCH];
    for (const name of ["docker", "podman"] as const) {
      for (const folder of folders) {
        const path = join(folder, name);
        try { await access(path, constants.X_OK); } catch { continue; }
        try {
          const result = await this.exec(path, ["version", "--format", "{{.Server.Version}}"], { timeoutMs: 8000 });
          const version = result.stdout.trim();
          if (result.code === 0 && version) return { name, path, version };
        } catch { /* An installed runtime whose engine is not running counts as missing. */ }
        break;
      }
    }
    // Apple's own container CLI, when Docker and Podman are absent: its system service must be running.
    for (const path of this.applePaths) {
      try { await access(path, constants.X_OK); } catch { continue; }
      try {
        const status = await this.exec(path, ["system", "status"], { timeoutMs: 8000 });
        if (status.code !== 0) continue;
        const version = (await this.exec(path, ["--version"], { timeoutMs: 8000 })).stdout.trim().split(/\s+/).at(-1) ?? "";
        return { name: "container", path, version };
      } catch { /* Not running. */ }
    }
    return null;
  }

  private async need(): Promise<SandboxRuntime> {
    const runtime = await this.detect();
    if (!runtime) throw new Error("No container runtime is running. Start Docker Desktop, Podman or Apple's container, then try again.");
    return runtime;
  }

  async status(botId: string): Promise<SandboxStatus> {
    const name = containerFor(botId);
    const runtime = await this.detect();
    if (!runtime) return { runtime: null, state: "missing", name, image: this.image, folder: null };
    if (runtime.name === "container") {
      const facts = (await this.exec(runtime.path, ["inspect", name], { timeoutMs: 8000 }));
      const parsed = facts.code === 0 ? parseAppleInspect(facts.stdout) : null;
      if (!parsed) return { runtime, state: "missing", name, image: this.image, folder: null };
      return { runtime, state: parsed.running ? "running" : "stopped", name, image: this.image, folder: parsed.mounts[0]?.source || null };
    }
    const result = await this.exec(runtime.path, ["inspect", "--format", "{{.State.Running}}|{{range .Mounts}}{{.Source}}{{end}}", name], { timeoutMs: 8000 });
    if (result.code !== 0) return { runtime, state: "missing", name, image: this.image, folder: null };
    const [running, folder] = result.stdout.trim().split("|");
    return { runtime, state: running === "true" ? "running" : "stopped", name, image: this.image, folder: folder || null };
  }

  async start(botId: string): Promise<SandboxStatus> { await this.lifecycle(botId, "start"); return this.status(botId); }
  async stop(botId: string): Promise<SandboxStatus> { await this.lifecycle(botId, "stop"); return this.status(botId); }
  /** Deletes the bot's own container only; the shared one outlives any single bot. */
  async remove(botId: string): Promise<SandboxStatus> {
    const runtime = await this.need();
    const result = await this.exec(runtime.path, runtime.name === "container" ? appleLifecycleArguments(sandboxName(botId), "rm") : ["rm", "--force", sandboxName(botId)], { timeoutMs: 60_000 });
    if (result.code !== 0 && !/no such/i.test(result.stderr)) throw new Error(`The sandbox did not delete: ${lastLine(result.stderr) || "the runtime refused it."}`);
    return this.status(botId);
  }
  private async lifecycle(botId: string, verb: string, ...flags: string[]): Promise<void> {
    const runtime = await this.need();
    const args = runtime.name === "container" && (verb === "start" || verb === "stop" || verb === "rm") ? appleLifecycleArguments(containerFor(botId), verb) : [verb, ...flags, containerFor(botId)];
    const result = await this.exec(runtime.path, args, { timeoutMs: 60_000 });
    if (result.code !== 0 && !(verb === "rm" && /no such/i.test(result.stderr))) throw new Error(`The sandbox did not ${verb === "rm" ? "delete" : verb}: ${lastLine(result.stderr) || "the runtime refused it."}`);
  }

  /** Runs a shell command inside the bot's running sandbox. */
  async run(botId: string, command: string, timeoutMs: number, signal: AbortSignal): Promise<{ code: number; output: string }> {
    const runtime = await this.need();
    const status = await this.status(botId);
    if (status.state === "missing") throw new Error("This bot has no sandbox yet. Ask the user to create one in its Screen tab.");
    if (status.state === "stopped") await this.lifecycle(botId, "start");
    const args = runtime.name === "container" ? ["exec", containerFor(botId), "sh", "-lc", `cd /work && ${command}`] : ["exec", "--workdir", "/work", containerFor(botId), "sh", "-lc", command];
    const result = await this.exec(runtime.path, args, { signal, timeoutMs });
    const output = `${result.stdout}${result.stderr ? `${result.stdout ? "\n" : ""}${result.stderr}` : ""}`;
    return { code: result.code, output: output.length > MAX_OUTPUT ? `...${output.slice(-MAX_OUTPUT)}` : output };
  }
}
const lastLine = (text: string) => text.trim().split("\n").at(-1)?.slice(0, 200) ?? "";
