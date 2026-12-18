import { connect } from "node:net";
import type { Duplex } from "node:stream";
import { DESKTOP_SCREEN } from "./desktop-image.js";
import type { ContainerFacts, DesktopHost, DesktopRunSpec, ExecOptions } from "./desktop-host.js";
import { encodePng } from "./png.js";
import type { SandboxRuntime } from "./sandbox.js";

const pause = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * A container runtime that exists only in memory, for CI and the end-to-end tests (no Docker there):
 * `EXP_CODE_DESKTOP_SANDBOX=stub`. The image "builds" in a few steps, containers keep their state,
 * input is recorded, screenshots are a plain picture, and the VNC tunnel goes to
 * `EXP_CODE_DESKTOP_SANDBOX_VNC` (host:port), a fake VNC server the test runs.
 */
export class StubDesktopHost implements DesktopHost {
  readonly kind = "simulated";
  readonly images = new Set<string>();
  readonly containers = new Map<string, ContainerFacts>();
  readonly input: string[][] = [];
  constructor(private readonly vnc: string | undefined, private readonly stepMs = 120, private readonly available = true) {}

  async detect(): Promise<SandboxRuntime | null> { return this.available ? { name: "docker", path: "/simulated/docker", version: "simulated" } : null; }
  async imageExists(tag: string): Promise<boolean> { return this.images.has(tag); }
  async buildImage(tag: string, _dockerfile: string, progress: (step: { step: number; of: number; label: string }) => void): Promise<void> {
    const steps = ["FROM debian:stable-slim", "apt-get install the desktop", "add the desktop user", "add the start scripts"];
    for (const [index, label] of steps.entries()) { progress({ step: index + 1, of: steps.length, label }); await pause(this.stepMs); }
    this.images.add(tag);
  }
  async inspect(name: string): Promise<ContainerFacts | null> { const facts = this.containers.get(name); return facts ? structuredClone(facts) : null; }
  async list(): Promise<string[]> { return [...this.containers.keys()]; }
  async run(spec: DesktopRunSpec): Promise<void> {
    if (this.containers.has(spec.name)) throw new Error(`Didn't start: the name "${spec.name}" is already in use.`);
    if (!this.images.has(spec.image)) throw new Error("Didn't start: the image is missing.");
    await pause(this.stepMs);
    this.containers.set(spec.name, {
      name: spec.name, status: "running", running: true, exitCode: 0, error: "", image: spec.image, labels: { ...spec.labels },
      mounts: spec.mounts.map((mount) => ({ source: mount.source.startsWith("/") ? mount.source : "", name: mount.source.startsWith("/") ? "" : mount.source, destination: mount.destination, rw: !mount.readOnly })),
      memory: 4 * 1024 ** 3, published: [], env: { ...spec.env },
    });
  }
  async lifecycle(name: string, verb: "start" | "stop" | "rm"): Promise<void> {
    const facts = this.containers.get(name);
    if (verb === "rm") { this.containers.delete(name); return; }
    if (!facts) throw new Error(`The desktop did not ${verb}: no such container.`);
    await pause(this.stepMs);
    facts.running = verb === "start";
    facts.status = facts.running ? "running" : "exited";
  }
  async removeVolume(): Promise<void> {}
  async exec(name: string, command: string[], options: ExecOptions) {
    const facts = this.containers.get(name);
    if (!facts?.running) return { code: 1, stdout: "", stderr: "container is not running" };
    options.signal?.throwIfAborted();
    const script = command.at(-1) ?? "";
    if (command[0] === "sh" && script.includes("import -window root")) {
      const width = Number(/-resize (\d+)x/.exec(script)?.[1] ?? 320);
      const height = Math.round(width * DESKTOP_SCREEN.height / DESKTOP_SCREEN.width);
      const shade = (this.input.length * 29) % 60;
      const pixels = new Uint8Array(width * height * 3);
      for (let i = 0; i < pixels.length; i += 3) { pixels[i] = 61 + shade; pixels[i + 1] = 74; pixels[i + 2] = 68; }
      return { code: 0, stdout: encodePng(width, height, pixels).toString("base64"), stderr: "" };
    }
    if (command[0] === "xdotool" || command[0] === "browser") this.input.push(command);
    return { code: 0, stdout: "", stderr: "" };
  }
  async tunnel(name: string): Promise<Duplex> {
    if (!this.containers.get(name)?.running) throw new Error("The desktop is not running.");
    const [host, port] = (this.vnc ?? "").split(":");
    if (!host || !port) throw new Error("The simulated desktop has no viewer.");
    const socket = connect({ host, port: Number(port) });
    await new Promise<void>((resolve, reject) => { socket.once("connect", resolve); socket.once("error", reject); });
    return socket;
  }
}
