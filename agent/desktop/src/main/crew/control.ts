import { chmod, lstat, mkdir, mkdtemp, rm, unlink } from "node:fs/promises";
import { createServer, type Server, type Socket } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { writeJson } from "../storage.js";
import type { ControlScope, ControlTokenRecord } from "./pairing.js";

/**
 * Crew's local control socket: how `exp-code crew` and `exp-code crew mcp` reach the running app.
 *
 * A Unix socket readable only by the user. Every request but `hello` and `pair` carries the
 * client's own key (pairing.ts), and each method needs the key's scope to cover it: `read` to look,
 * `control` to change anything. Requests and replies are single JSON lines:
 * `{"id":1,"token":"ect_...","method":"list","params":{}}` and `{"id":1,"result":...}` or
 * `{"id":1,"error":{"code":"busy","message":"..."}}`. Nothing listens on the network.
 */
export const CONTROL_FILE = "control.json";
/** The shared key file of protocol 1; removed at start so no client keeps reading it. */
const LEGACY_TOKEN_FILE = "control-token";
export const CONTROL_PROTOCOL = 2;
const MAX_LINE = 4 * 1024 * 1024;
const MAX_CONNECTIONS = 16;
const MAX_PENDING_PER_CONNECTION = 8;
/** Unix socket paths are limited to about 104 bytes on macOS. */
const MAX_SOCKET_PATH = 100;

export const controlErrorCodes = ["invalid", "unauthorized", "forbidden", "not_found", "busy", "needs_input", "timeout", "failed", "unavailable"] as const;
export type ControlErrorCode = typeof controlErrorCodes[number];
/** An error a client shows as is, with a code it maps to an exit status. */
export class ControlError extends Error {
  constructor(readonly code: ControlErrorCode, message: string) { super(message); }
}

/** The key a request came with; null for the two methods that need none. */
export interface ControlCaller { token: ControlTokenRecord | null }
export type ControlHandler = (method: string, params: Record<string, unknown>, signal: AbortSignal, caller: ControlCaller) => Promise<unknown>;
/** `public`: no key (hello, pair). Undefined: no such method. */
export type MethodAccess = "public" | ControlScope;
export interface ControlAuth {
  access(method: string): MethodAccess | undefined;
  verify(token: unknown): ControlTokenRecord | null;
}

/** The discovery file clients read: where the socket is. It holds no secret. */
export interface ControlDiscovery { protocol: number; socket: string; pid: number; version: string }

export class CrewControlServer {
  private server: Server | null = null;
  private socketPath = "";
  private privateDir: string | null = null;
  private readonly sockets = new Set<Socket>();
  constructor(private readonly dir: string, private readonly version: string, private readonly auth: ControlAuth, private readonly handle: ControlHandler) {}

  get socket(): string { return this.socketPath; }

  async start(): Promise<void> {
    await mkdir(this.dir, { recursive: true, mode: 0o700 });
    await rm(join(this.dir, LEGACY_TOKEN_FILE), { force: true });
    let path = join(this.dir, "control.sock");
    if (Buffer.byteLength(path) > MAX_SOCKET_PATH) {
      this.privateDir = await mkdtemp(join(tmpdir(), "exp-crew-"));
      await chmod(this.privateDir, 0o700);
      path = join(this.privateDir, "control.sock");
    }
    // The app holds a single-instance lock, so a socket left here is from a run that crashed.
    const stale = await lstat(path).catch(() => null);
    if (stale?.isSocket()) await unlink(path);
    const server = createServer((socket) => this.accept(socket));
    server.maxConnections = MAX_CONNECTIONS;
    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(path, () => { server.off("error", reject); resolve(); });
    });
    await chmod(path, 0o600);
    this.server = server;
    this.socketPath = path;
    const discovery: ControlDiscovery = { protocol: CONTROL_PROTOCOL, socket: path, pid: process.pid, version: this.version };
    await writeJson(join(this.dir, CONTROL_FILE), discovery);
  }

  async close(): Promise<void> {
    for (const socket of this.sockets) socket.destroy();
    const server = this.server;
    this.server = null;
    if (server) await new Promise<void>((resolve) => server.close(() => resolve()));
    await rm(join(this.dir, CONTROL_FILE), { force: true });
    if (this.privateDir) await rm(this.privateDir, { recursive: true, force: true });
    else if (this.socketPath) await rm(this.socketPath, { force: true });
  }

  private accept(socket: Socket): void {
    this.sockets.add(socket);
    const abort = new AbortController();
    let buffer = "";
    let pending = 0;
    const write = (value: unknown) => { if (!socket.destroyed) socket.write(`${JSON.stringify(value)}\n`); };
    socket.setEncoding("utf8");
    socket.on("data", (chunk: string) => {
      buffer += chunk;
      if (buffer.length > MAX_LINE && !buffer.includes("\n")) {
        write({ id: null, error: { code: "invalid", message: "This request is too large." } });
        socket.destroy();
        return;
      }
      let newline: number;
      while ((newline = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, newline).trim();
        buffer = buffer.slice(newline + 1);
        if (!line) continue;
        let request: { id?: unknown; token?: unknown; method?: unknown; params?: unknown };
        try { request = JSON.parse(line) as typeof request; } catch { write({ id: null, error: { code: "invalid", message: "Each request is one JSON line." } }); continue; }
        const id = typeof request.id === "number" || typeof request.id === "string" ? request.id : null;
        if (typeof request.method !== "string") { write({ id, error: { code: "invalid", message: "Name a method." } }); continue; }
        const access = this.auth.access(request.method);
        if (!access) { write({ id, error: { code: "invalid", message: `Unknown method "${request.method}". The Crew app (${this.version}) and this exp-code may be different versions.` } }); continue; }
        const token = access === "public" ? null : this.auth.verify(request.token);
        if (access !== "public" && !token) {
          write({ id, error: { code: "unauthorized", message: request.token === undefined ? "This program has no key for the Crew app. Run exp-code crew login." : "The Crew app does not know this key (revoked or expired). Run exp-code crew login again." } });
          continue;
        }
        if (access === "control" && token?.scope === "read") { write({ id, error: { code: "forbidden", message: `This key (${token.name}) may only read. Sign in with a control key to change anything.` } }); continue; }
        if (pending >= MAX_PENDING_PER_CONNECTION) { write({ id, error: { code: "busy", message: "Too many requests at once on this connection." } }); continue; }
        const params = request.params && typeof request.params === "object" && !Array.isArray(request.params) ? request.params as Record<string, unknown> : {};
        pending += 1;
        void this.handle(request.method, params, abort.signal, { token }).then((result) => write({ id, result: result ?? null }), (error: unknown) => {
          const code: ControlErrorCode = error instanceof ControlError ? error.code : "failed";
          write({ id, error: { code, message: (error as Error).message ?? "The request failed." } });
        }).finally(() => { pending -= 1; });
      }
    });
    socket.on("close", () => { abort.abort(); this.sockets.delete(socket); });
    socket.on("error", () => socket.destroy());
  }
}
