import { spawn as spawnProcess } from "node:child_process";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Duplex, type Readable, type Writable } from "node:stream";
import { buildStep, DESKTOP_DISPLAY, DESKTOP_HOME, DESKTOP_USER, DESKTOP_VNC_PORT } from "./desktop-image.js";
import { appleExecArguments, appleLifecycleArguments, appleRunArguments, parseAppleInspect, parseAppleList } from "./apple-container.js";
import { execProgram, LocalSandboxes, type Exec, type SandboxRuntime } from "./sandbox.js";

/** What the app knows about one container, read from the runtime's `inspect`. */
export interface ContainerFacts {
  name: string;
  /** The runtime's word: created, running, paused, restarting, exited, dead, removing. */
  status: string;
  running: boolean;
  exitCode: number;
  error: string;
  image: string;
  labels: Record<string, string>;
  mounts: { source: string; name: string; destination: string; rw: boolean }[];
  /** The memory limit in bytes; 0 is none. */
  memory: number;
  /** Host addresses of published ports. A private desktop publishes none. */
  published: string[];
  env: Record<string, string>;
}

/** How to create a desktop container. */
export interface DesktopRunSpec {
  name: string;
  image: string;
  labels: Record<string, string>;
  env: Record<string, string>;
  /** Host folder (or named volume) to container path. */
  mounts: { source: string; destination: string; readOnly?: boolean }[];
  memory: string;
  cpus: string;
}

export interface ExecOptions { user?: string; env?: Record<string, string>; detach?: boolean; timeoutMs: number; signal?: AbortSignal }
export type BuildProgress = (progress: { step: number; of: number; label: string }) => void;

/** The container runtime as the private desktop feature uses it. Docker or Podman for real; a simulation in tests. */
export interface DesktopHost {
  /** "docker", "podman" or "simulated". */
  readonly kind: string;
  detect(refresh?: boolean): Promise<SandboxRuntime | null>;
  imageExists(tag: string): Promise<boolean>;
  buildImage(tag: string, dockerfile: string, progress: BuildProgress, signal?: AbortSignal): Promise<void>;
  inspect(name: string): Promise<ContainerFacts | null>;
  /** Names of every container whose name starts with `exp-crew-`. */
  list(): Promise<string[]>;
  run(spec: DesktopRunSpec): Promise<void>;
  lifecycle(name: string, verb: "start" | "stop" | "rm"): Promise<void>;
  removeVolume(name: string): Promise<void>;
  exec(name: string, command: string[], options: ExecOptions): Promise<{ code: number; stdout: string; stderr: string }>;
  /** A byte stream to the VNC server inside the container (its loopback). */
  tunnel(name: string): Promise<Duplex>;
}

/** A child process with piped streams, injected for tests. */
export interface Spawned { stdin: Writable; stdout: Readable; stderr: Readable; kill(): void; on(event: "close", listener: (code: number | null) => void): unknown; on(event: "error", listener: (error: Error) => void): unknown }
export type Spawn = (file: string, args: string[]) => Spawned;
const spawnPiped: Spawn = (file, args) => spawnProcess(file, args, { stdio: ["pipe", "pipe", "pipe"] });

const lastLine = (text: string) => text.trim().split("\n").at(-1)?.slice(0, 200) ?? "";

/** Reads one `inspect` JSON document (Docker's and Podman's share these fields). */
export function parseInspect(text: string): ContainerFacts | null {
  let value: unknown;
  try { value = JSON.parse(text); } catch { return null; }
  const record = (Array.isArray(value) ? value[0] : value) as Record<string, any> | undefined;
  if (!record || typeof record !== "object") return null;
  const state = record.State ?? {};
  const config = record.Config ?? {};
  const ports = record.NetworkSettings?.Ports ?? {};
  const published: string[] = [];
  for (const bindings of Object.values(ports as Record<string, { HostIp?: string }[] | null>)) {
    for (const binding of bindings ?? []) published.push(binding.HostIp || "0.0.0.0");
  }
  const env: Record<string, string> = {};
  for (const entry of (config.Env ?? []) as string[]) {
    const at = entry.indexOf("=");
    if (at > 0) env[entry.slice(0, at)] = entry.slice(at + 1);
  }
  return {
    name: String(record.Name ?? "").replace(/^\//, ""),
    status: String(state.Status ?? (state.Running ? "running" : "exited")),
    running: state.Running === true,
    exitCode: typeof state.ExitCode === "number" ? state.ExitCode : 0,
    error: typeof state.Error === "string" ? state.Error : "",
    image: String(config.Image ?? ""),
    labels: { ...(config.Labels ?? {}) },
    mounts: ((record.Mounts ?? []) as Record<string, unknown>[]).map((mount) => ({
      source: String(mount.Source ?? ""), name: String(mount.Name ?? ""), destination: String(mount.Destination ?? ""), rw: mount.RW !== false,
    })),
    memory: Number(record.HostConfig?.Memory ?? 0) || 0,
    published,
    env,
  };
}

/** The arguments of `run` for a desktop: limits, labels, mounts, and no published ports. */
export function runArguments(spec: DesktopRunSpec): string[] {
  const args = ["run", "--detach", "--name", spec.name, "--hostname", "desktop", "--init",
    "--memory", spec.memory, "--cpus", spec.cpus, "--shm-size", "1g", "--pids-limit", "2048", "--security-opt", "no-new-privileges"];
  for (const [key, value] of Object.entries(spec.labels)) args.push("--label", `${key}=${value}`);
  for (const [key, value] of Object.entries(spec.env)) args.push("--env", `${key}=${value}`);
  for (const mount of spec.mounts) args.push("--volume", `${mount.source}:${mount.destination}${mount.readOnly ? ":ro" : ""}`);
  args.push("--workdir", "/work", spec.image);
  return args;
}

/** Docker, Podman or Apple's container CLI, through their command line (never a shell). */
export class CliDesktopHost implements DesktopHost {
  readonly kind = "cli";
  constructor(private readonly sandboxes: LocalSandboxes, private readonly exec_: Exec = execProgram, private readonly spawn: Spawn = spawnPiped) {}

  detect(refresh = false): Promise<SandboxRuntime | null> {
    if (refresh) this.sandboxes.refresh();
    return this.sandboxes.detect();
  }
  private async runtime(): Promise<SandboxRuntime> {
    const runtime = await this.detect();
    if (!runtime) throw new Error("No container app is running. Open Docker, Podman or Apple's container, then check again.");
    return runtime;
  }
  private async cli(args: string[], timeoutMs = 60_000, signal?: AbortSignal) {
    return this.exec_((await this.runtime()).path, args, { timeoutMs, ...(signal ? { signal } : {}) });
  }
  private async apple(): Promise<boolean> { return (await this.runtime()).name === "container"; }

  async imageExists(tag: string): Promise<boolean> {
    return (await this.cli(await this.apple() ? ["image", "inspect", tag] : ["image", "inspect", "--format", "{{.Id}}", tag], 20_000)).code === 0;
  }

  async buildImage(tag: string, dockerfile: string, progress: BuildProgress, signal?: AbortSignal): Promise<void> {
    const runtime = await this.runtime();
    const folder = await mkdtemp(join(tmpdir(), "exp-crew-desktop-"));
    try {
      await writeFile(join(folder, "Dockerfile"), dockerfile);
      const args = runtime.name === "container" ? ["build", "--tag", tag, "--file", join(folder, "Dockerfile"), folder]
        : ["build", ...(runtime.name === "docker" ? ["--progress=plain"] : []), "--tag", tag, "--label", "exp-code.crew=1", folder];
      const child = this.spawn(runtime.path, args);
      const stop = () => child.kill();
      signal?.addEventListener("abort", stop, { once: true });
      let tail = "";
      const read = (chunk: Buffer) => {
        const lines = (tail + chunk.toString("utf8")).split("\n");
        tail = lines.pop() ?? "";
        for (const line of lines) { const step = buildStep(line); if (step) progress(step); }
      };
      let output = "";
      child.stdout.on("data", read);
      child.stderr.on("data", (chunk: Buffer) => { read(chunk); output = (output + chunk.toString("utf8")).slice(-4000); });
      const code = await new Promise<number | null>((resolve, reject) => { child.on("close", resolve); child.on("error", reject); });
      signal?.removeEventListener("abort", stop);
      if (signal?.aborted) throw new Error("Stopped.");
      if (code !== 0) throw new Error(`The desktop image did not build: ${lastLine(output) || `exit code ${code}`}`);
    } finally {
      await rm(folder, { recursive: true, force: true });
    }
  }

  async inspect(name: string): Promise<ContainerFacts | null> {
    if (await this.apple()) {
      const result = await this.cli(["inspect", name], 15_000);
      return result.code === 0 ? parseAppleInspect(result.stdout) : null;
    }
    const result = await this.cli(["inspect", "--type", "container", name], 15_000);
    return result.code === 0 ? parseInspect(result.stdout) : null;
  }
  async list(): Promise<string[]> {
    const apple = await this.apple();
    const result = await this.cli(apple ? ["list", "--all", "--format", "json"] : ["ps", "--all", "--filter", "name=exp-crew-", "--format", "{{.Names}}"], 15_000);
    if (result.code !== 0) throw new Error(`Could not list containers: ${lastLine(result.stderr)}`);
    const names = apple ? parseAppleList(result.stdout) : result.stdout.split("\n").map((line) => line.trim());
    return names.filter((name) => name.startsWith("exp-crew-"));
  }
  async run(spec: DesktopRunSpec): Promise<void> {
    const result = await this.cli(await this.apple() ? appleRunArguments(spec) : runArguments(spec), 5 * 60_000);
    if (result.code !== 0) throw new Error(`Didn't start: ${lastLine(result.stderr) || "the runtime refused it."}`);
  }
  async lifecycle(name: string, verb: "start" | "stop" | "rm"): Promise<void> {
    const result = await this.cli(await this.apple() ? appleLifecycleArguments(name, verb) : verb === "rm" ? ["rm", "--force", name] : verb === "stop" ? ["stop", "--time", "5", name] : ["start", name], 60_000);
    if (result.code !== 0 && !(verb === "rm" && /no such/i.test(result.stderr))) {
      throw new Error(`The desktop did not ${verb === "rm" ? "delete" : verb}: ${lastLine(result.stderr) || "the runtime refused it."}`);
    }
  }
  async removeVolume(name: string): Promise<void> {
    const result = await this.cli(await this.apple() ? ["volume", "delete", name] : ["volume", "rm", "--force", name], 60_000);
    if (result.code !== 0 && !/no such|not found/i.test(result.stderr)) throw new Error(`Could not delete the desktop's saved data: ${lastLine(result.stderr)}`);
  }
  async exec(name: string, command: string[], options: ExecOptions) {
    if (await this.apple()) return this.cli(appleExecArguments(name, command, options), options.timeoutMs, options.signal);
    const args = ["exec", ...(options.detach ? ["--detach"] : []), ...(options.user ? ["--user", options.user] : [])];
    for (const [key, value] of Object.entries(options.env ?? {})) args.push("--env", `${key}=${value}`);
    return this.cli([...args, name, ...command], options.timeoutMs, options.signal);
  }
  async tunnel(name: string): Promise<Duplex> {
    const runtime = await this.runtime();
    const child = this.spawn(runtime.path, runtime.name === "container" ? appleExecArguments(name, ["socat", "STDIO", `TCP:127.0.0.1:${DESKTOP_VNC_PORT}`], {}, true)
      : ["exec", "--interactive", name, "socat", "STDIO", `TCP:127.0.0.1:${DESKTOP_VNC_PORT}`]);
    const stream = Duplex.from({ readable: child.stdout, writable: child.stdin });
    stream.on("close", () => child.kill());
    child.on("close", () => stream.destroy());
    child.on("error", (error) => stream.destroy(error));
    return stream;
  }
}

/** How input and screenshots run inside a desktop: as its user, on its display. */
export const DESKTOP_SESSION: Pick<ExecOptions, "user" | "env"> = { user: DESKTOP_USER, env: { DISPLAY: DESKTOP_DISPLAY, HOME: DESKTOP_HOME } };
