import { spawn } from "node:child_process";
import { access, constants } from "node:fs/promises";
import { createInterface } from "node:readline";

/** A modifier key the helper reports. */
export type Modifier = "control" | "option" | "shift" | "cmd" | "fn";
export const MODIFIERS: readonly Modifier[] = ["control", "option", "shift", "cmd", "fn"];

/** Where the helper stands. "unavailable" when this platform or build has none (Linux, or no swiftc at build time). */
export type HelperStatus = "starting" | "running" | "restarting" | "stopped" | "unavailable";
export interface HelperState { status: HelperStatus; restarts: number; problem: string | null }
export interface HelperPermissions { accessibility: boolean; screen: boolean }
export interface ElementInfo { app?: string; role?: string; name?: string; value?: string }

/** The process the helper runs as; injected so tests stub it. */
export interface HelperProcess {
  stdin: { write(line: string): unknown; end(): void } | null;
  stdout: NodeJS.ReadableStream | null;
  kill(): unknown;
  on(event: "exit", listener: (code: number | null) => void): unknown;
  on(event: "error", listener: (error: Error) => void): unknown;
}
export type SpawnHelper = (path: string) => HelperProcess;
const spawnProcess: SpawnHelper = (path) => spawn(path, [], { stdio: ["pipe", "pipe", "ignore"] });

export interface NativeHelperOptions {
  /** The built helper binary. */
  path: string | null;
  spawn?: SpawnHelper;
  /** How often the watchdog pings, and how long a reply may take. */
  pingMs?: number;
  timeoutMs?: number;
  /** At most this many restarts in `restartWindowMs`; after that the helper stays stopped until `start()`. */
  maxRestarts?: number;
  restartWindowMs?: number;
}

interface Pending { resolve(value: Record<string, unknown>): void; reject(error: Error): void; timer: ReturnType<typeof setTimeout> }

/**
 * The small native helper Crew ships for macOS (src/native/macos/crew-helper.swift): held modifier
 * keys from any app, the pointer, permission status and Quartz input. One process per app,
 * started on first use, pinged by a watchdog and restarted with backoff when it dies or hangs.
 */
export class NativeHelper {
  private process: HelperProcess | null = null;
  private readonly pending = new Map<number, Pending>();
  private nextId = 1;
  private state: HelperState;
  private restartTimes: number[] = [];
  private watchdog: ReturnType<typeof setInterval> | null = null;
  private restartTimer: ReturnType<typeof setTimeout> | null = null;
  private ready: Promise<void> | null = null;
  private readonly flagListeners = new Set<(flags: Modifier[]) => void>();
  private readonly stateListeners = new Set<(state: HelperState) => void>();
  private flags: Modifier[] = [];
  private wanted = false;

  constructor(private readonly options: NativeHelperOptions) {
    this.state = { status: options.path ? "stopped" : "unavailable", restarts: 0, problem: options.path ? null : "This build has no native helper." };
  }

  get status(): HelperState { return { ...this.state }; }
  /** The modifier keys held now (empty while the helper is not running). */
  get heldModifiers(): Modifier[] { return [...this.flags]; }

  onFlags(listener: (flags: Modifier[]) => void): () => void { this.flagListeners.add(listener); return () => this.flagListeners.delete(listener); }
  onState(listener: (state: HelperState) => void): () => void { this.stateListeners.add(listener); return () => this.stateListeners.delete(listener); }
  private setState(change: Partial<HelperState>): void {
    this.state = { ...this.state, ...change };
    for (const listener of this.stateListeners) listener(this.status);
  }

  /** Starts the helper (once) and resolves when it says it is ready. */
  async start(): Promise<void> {
    if (!this.options.path) throw new Error(this.state.problem ?? "No native helper.");
    this.wanted = true;
    if (this.ready) return this.ready;
    this.ready = this.launch();
    return this.ready;
  }

  private async launch(): Promise<void> {
    const path = this.options.path!;
    await access(path, constants.X_OK).catch(() => { throw new Error("The native helper is missing from this build."); });
    this.setState({ status: this.state.restarts ? "restarting" : "starting", problem: null });
    const child = (this.options.spawn ?? spawnProcess)(path);
    this.process = child;
    let announced = false;
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("The native helper did not start.")), this.options.timeoutMs ?? 5000);
      child.on("error", (error) => { clearTimeout(timer); reject(error); });
      child.on("exit", (code) => {
        clearTimeout(timer);
        if (!announced) reject(new Error(`The native helper exited (${code ?? "signal"}).`));
        if (this.process === child) this.died(`The native helper exited (${code ?? "signal"}).`);
      });
      if (!child.stdout) { reject(new Error("The native helper has no output.")); return; }
      createInterface({ input: child.stdout }).on("line", (line) => {
        let message: Record<string, unknown>;
        try { message = JSON.parse(line) as Record<string, unknown>; } catch { return; }
        if (message.type === "ready") { announced = true; clearTimeout(timer); resolve(); return; }
        if (message.type === "flags" && Array.isArray(message.flags)) {
          this.flags = message.flags.filter((flag): flag is Modifier => MODIFIERS.includes(flag as Modifier));
          for (const listener of this.flagListeners) listener(this.heldModifiers);
          return;
        }
        if (typeof message.id === "number") {
          const request = this.pending.get(message.id);
          if (!request) return;
          this.pending.delete(message.id);
          clearTimeout(request.timer);
          if (message.ok === true) request.resolve(message); else request.reject(new Error(typeof message.error === "string" ? message.error : "The native helper refused."));
        }
      });
    }).catch((error: Error) => {
      if (this.process === child) { this.process = null; child.kill(); }
      this.ready = null;
      this.setState({ status: "stopped", problem: error.message });
      throw error;
    });
    this.setState({ status: "running", problem: null });
    this.watchdog ??= setInterval(() => {
      if (this.state.status !== "running") return;
      this.request("ping").catch(() => this.died("The native helper stopped answering."));
    }, this.options.pingMs ?? 5000);
  }

  /** The process died or hung: fail its requests and start a new one, unless it restarts too often. */
  private died(problem: string): void {
    const child = this.process;
    this.process = null;
    this.ready = null;
    child?.kill();
    this.flags = [];
    for (const listener of this.flagListeners) listener([]);
    for (const [id, request] of this.pending) { clearTimeout(request.timer); request.reject(new Error(problem)); this.pending.delete(id); }
    if (!this.wanted) { this.setState({ status: "stopped", problem }); return; }
    const now = Date.now();
    this.restartTimes = this.restartTimes.filter((at) => now - at < (this.options.restartWindowMs ?? 60_000));
    if (this.restartTimes.length >= (this.options.maxRestarts ?? 5)) {
      this.setState({ status: "stopped", problem: `${problem} It stopped after restarting ${this.restartTimes.length} times.` });
      return;
    }
    this.restartTimes.push(now);
    this.setState({ status: "restarting", restarts: this.state.restarts + 1, problem });
    const delay = Math.min(8000, 250 * 2 ** (this.restartTimes.length - 1));
    this.restartTimer = setTimeout(() => { this.restartTimer = null; void this.start().catch(() => {}); }, delay);
  }

  /** Sends one command and waits for its answer. */
  async request(cmd: "ping" | "permissions" | "pointer" | "element" | "press" | "input", extra: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
    if (!this.process?.stdin) await this.start();
    const stdin = this.process?.stdin;
    if (!stdin) throw new Error("The native helper is not running.");
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => { this.pending.delete(id); reject(new Error("The native helper did not answer.")); }, this.options.timeoutMs ?? 5000);
      this.pending.set(id, { resolve, reject, timer });
      stdin.write(`${JSON.stringify({ id, cmd, ...extra })}\n`);
    });
  }

  async permissions(): Promise<HelperPermissions> {
    const answer = await this.request("permissions");
    return { accessibility: answer.accessibility === true, screen: answer.screen === true };
  }
  async pointer(): Promise<{ x: number; y: number }> {
    const answer = await this.request("pointer");
    return { x: Number(answer.x), y: Number(answer.y) };
  }
  async input(action: Record<string, unknown>): Promise<void> { await this.request("input", { action }); }
  /** Presses the button, link, checkbox or menu item under a point through accessibility, without moving the pointer. */
  async press(x: number, y: number): Promise<boolean> { return (await this.request("press", { x, y })).pressed === true; }
  /** The accessibility element under a screen point (needs Accessibility): its app, role, name and value. */
  async element(x: number, y: number): Promise<ElementInfo> {
    const answer = await this.request("element", { x, y });
    const text = (key: string) => typeof answer[key] === "string" ? answer[key] as string : undefined;
    return { ...(text("app") ? { app: text("app") } : {}), ...(text("role") ? { role: text("role") } : {}), ...(text("name") ? { name: text("name") } : {}), ...(text("value") ? { value: text("value") } : {}) };
  }

  /** Stops the helper and the watchdog; `start()` starts it again. */
  stop(): void {
    this.wanted = false;
    if (this.watchdog) clearInterval(this.watchdog);
    if (this.restartTimer) clearTimeout(this.restartTimer);
    this.watchdog = null;
    const child = this.process;
    this.process = null;
    this.ready = null;
    child?.stdin?.end();
    child?.kill();
    this.flags = [];
    if (this.state.status !== "unavailable") this.setState({ status: "stopped" });
  }
}
