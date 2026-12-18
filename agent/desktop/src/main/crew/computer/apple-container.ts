import type { ContainerFacts, DesktopRunSpec, ExecOptions } from "./desktop-host.js";

/**
 * Apple's `container` command line (macOS 15+ on Apple silicon), which runs each container in its own
 * lightweight VM. Its verbs and JSON differ from Docker's; this module maps between them. Crew uses
 * it only when Docker and Podman are absent.
 */
export const APPLE_CONTAINER_PATHS = ["/usr/local/bin/container", "/opt/homebrew/bin/container"];

/** `container run` for a desktop. Apple's CLI has no --init, --shm-size or --pids-limit: each container is already a VM. */
export function appleRunArguments(spec: DesktopRunSpec): string[] {
  const args = ["run", "--detach", "--name", spec.name, "--memory", spec.memory, "--cpus", spec.cpus];
  for (const [key, value] of Object.entries(spec.labels)) args.push("--label", `${key}=${value}`);
  for (const [key, value] of Object.entries(spec.env)) args.push("--env", `${key}=${value}`);
  for (const mount of spec.mounts) args.push("--volume", `${mount.source}:${mount.destination}${mount.readOnly ? ":ro" : ""}`);
  args.push("--workdir", "/work", spec.image);
  return args;
}

/** `container exec`: a detached command runs in the background of a shell, as the CLI has no --detach. */
export function appleExecArguments(name: string, command: string[], options: Pick<ExecOptions, "user" | "env" | "detach">, interactive = false): string[] {
  const args = ["exec", ...(interactive ? ["--interactive"] : []), ...(options.user ? ["--user", options.user] : [])];
  for (const [key, value] of Object.entries(options.env ?? {})) args.push("--env", `${key}=${value}`);
  const quoted = command.map((part) => `'${part.replaceAll("'", "'\\''")}'`).join(" ");
  return [...args, name, ...(options.detach ? ["sh", "-c", `${quoted} > /dev/null 2>&1 &`] : command)];
}

export const appleLifecycleArguments = (name: string, verb: "start" | "stop" | "rm"): string[] =>
  verb === "rm" ? ["delete", "--force", name] : verb === "stop" ? ["stop", name] : ["start", name];

type Json = Record<string, unknown>;
const object = (value: unknown): Json => value && typeof value === "object" && !Array.isArray(value) ? value as Json : {};

/** Reads `container inspect` (an array of { status, configuration }) into the facts the desktop feature checks. */
export function parseAppleInspect(text: string): ContainerFacts | null {
  let value: unknown;
  try { value = JSON.parse(text); } catch { return null; }
  const record = object(Array.isArray(value) ? value[0] : value);
  const configuration = object(record.configuration);
  if (!configuration.id) return null;
  const env: Record<string, string> = {};
  for (const entry of (object(configuration.initProcess).environment ?? []) as string[]) {
    const at = typeof entry === "string" ? entry.indexOf("=") : -1;
    if (at > 0) env[entry.slice(0, at)] = entry.slice(at + 1);
  }
  const status = String(record.status ?? "stopped");
  return {
    name: String(configuration.id),
    status: status === "running" ? "running" : status === "stopped" ? "exited" : status,
    running: status === "running",
    exitCode: 0,
    error: "",
    image: String(object(configuration.image).reference ?? ""),
    labels: Object.fromEntries(Object.entries(object(configuration.labels)).map(([key, label]) => [key, String(label)])),
    mounts: ((configuration.mounts ?? []) as Json[]).map((mount) => {
      const options = (mount.options ?? []) as string[];
      const source = String(mount.source ?? "");
      return { source, name: source.startsWith("/") ? "" : source, destination: String(mount.destination ?? ""), rw: !options.includes("ro") };
    }),
    memory: Number(object(configuration.resources).memoryInBytes ?? 0) || 0,
    // Apple's containers publish nothing unless asked; the desktop never asks.
    published: ((configuration.publishedPorts ?? []) as Json[]).map((port) => String(port.hostAddress ?? "0.0.0.0")),
    env,
  };
}

/** Names from `container list --all --format json`. */
export function parseAppleList(text: string): string[] {
  try {
    const value = JSON.parse(text) as unknown;
    return (Array.isArray(value) ? value : []).map((entry) => String(object(object(entry).configuration).id ?? "")).filter(Boolean);
  } catch { return []; }
}
