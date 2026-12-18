import { createHash, randomBytes } from "node:crypto";
import { readFile } from "node:fs/promises";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo, Socket } from "node:net";
import { join } from "node:path";
import type { Duplex } from "node:stream";

/** The viewer page's files, served from the built renderer folder. Nothing else is served. */
const PAGES: Readonly<Record<string, string>> = {
  "/viewer.html": "text/html; charset=utf-8", "/viewer.js": "text/javascript; charset=utf-8", "/viewer.css": "text/css; charset=utf-8",
  "/app.css": "text/css; charset=utf-8", "/fonts/geist.woff2": "font/woff2", "/fonts/geist-mono.woff2": "font/woff2",
};
const GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_FRAME = 16 * 1024 * 1024;

/** Opens the byte stream a grant points at (the VNC server inside a desktop). */
export type RelayConnect = (target: string) => Promise<Duplex>;
interface Grant { target: string; active: Duplex | null }

/**
 * The viewer's only door into a desktop: an HTTP server on 127.0.0.1 that serves the viewer page and
 * relays a WebSocket to the desktop's VNC stream. A connection needs an unguessable token granted
 * for one viewer window (revoked when it closes), the loopback Host and the server's own Origin, so
 * neither other machines nor web pages in a browser can reach a desktop. One connection per token.
 */
export class ViewerRelay {
  private server: Server | null = null;
  private port = 0;
  private readonly grants = new Map<string, Grant>();
  constructor(private readonly connect: RelayConnect, private readonly pageDir: string) {}

  /** Starts listening on a random loopback port; returns it. */
  async start(): Promise<number> {
    if (this.server) return this.port;
    const server = createServer((request, response) => void this.serve(request, response));
    server.on("upgrade", (request, socket) => void this.upgrade(request, socket as Socket));
    await new Promise<void>((resolve, reject) => { server.once("error", reject); server.listen(0, "127.0.0.1", resolve); });
    this.server = server;
    this.port = (server.address() as AddressInfo).port;
    return this.port;
  }
  get origin(): string { return `http://127.0.0.1:${this.port}`; }

  /** A token for one viewer of `target`. */
  grant(target: string): string {
    const token = randomBytes(24).toString("base64url");
    this.grants.set(token, { target, active: null });
    return token;
  }
  revoke(token: string): void {
    this.grants.get(token)?.active?.destroy();
    this.grants.delete(token);
  }
  /** Ends every viewer of a target (the desktop stopped or was deleted). */
  revokeTarget(target: string): void {
    for (const [token, grant] of this.grants) if (grant.target === target) this.revoke(token);
  }
  async close(): Promise<void> {
    for (const token of [...this.grants.keys()]) this.revoke(token);
    const server = this.server;
    this.server = null;
    if (server) await new Promise<void>((resolve) => { server.closeAllConnections(); server.close(() => resolve()); });
  }

  /** The Content-Security-Policy of the viewer page: its own files and this relay's WebSocket only. */
  policy(): string {
    return `default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data: blob:; connect-src ws://127.0.0.1:${this.port}; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`;
  }

  private loopbackHost(request: IncomingMessage): boolean {
    return request.headers.host === `127.0.0.1:${this.port}`;
  }

  private async serve(request: IncomingMessage, response: ServerResponse): Promise<void> {
    const path = (request.url ?? "/").split("?")[0]!;
    const type = PAGES[path];
    if (request.method !== "GET" || !type || !this.loopbackHost(request)) { response.writeHead(404).end(); return; }
    try {
      const body = await readFile(join(this.pageDir, path.slice(1)));
      response.writeHead(200, { "Content-Type": type, "Content-Security-Policy": this.policy(), "X-Content-Type-Options": "nosniff",
        "Cache-Control": "no-store", "Referrer-Policy": "no-referrer", "Cross-Origin-Resource-Policy": "same-origin" }).end(body);
    } catch {
      response.writeHead(404).end();
    }
  }

  private async upgrade(request: IncomingMessage, socket: Socket): Promise<void> {
    const refuse = (status: string) => { socket.end(`HTTP/1.1 ${status}\r\nConnection: close\r\n\r\n`); };
    const token = /^\/relay\/([A-Za-z0-9_-]{16,64})$/.exec(request.url ?? "")?.[1];
    const grant = token ? this.grants.get(token) : undefined;
    const key = request.headers["sec-websocket-key"];
    if (!this.loopbackHost(request) || request.headers.origin !== this.origin) { refuse("403 Forbidden"); return; }
    if (!grant || typeof key !== "string" || request.headers["sec-websocket-version"] !== "13") { refuse("403 Forbidden"); return; }
    if (grant.active) { refuse("409 Conflict"); return; }
    let target: Duplex;
    try { target = await this.connect(grant.target); } catch { refuse("502 Bad Gateway"); return; }
    if (this.grants.get(token!) !== grant || socket.destroyed) { target.destroy(); socket.destroy(); return; }
    grant.active = target;
    const offered = String(request.headers["sec-websocket-protocol"] ?? "").split(",").map((part) => part.trim()).filter(Boolean);
    const accept = createHash("sha1").update(key + GUID).digest("base64");
    socket.write(["HTTP/1.1 101 Switching Protocols", "Upgrade: websocket", "Connection: Upgrade", `Sec-WebSocket-Accept: ${accept}`,
      ...(offered.includes("binary") ? ["Sec-WebSocket-Protocol: binary"] : []), "", ""].join("\r\n"));
    socket.setNoDelay(true);
    const end = () => {
      if (grant.active === target) grant.active = null;
      target.destroy();
      if (!socket.destroyed) socket.end(encodeFrame(0x8, Buffer.alloc(0)));
    };
    target.on("data", (chunk: Buffer) => { if (!socket.destroyed) socket.write(encodeFrame(0x2, chunk)); });
    target.on("close", end);
    target.on("error", end);
    const frames = new FrameReader((opcode, payload) => {
      switch (opcode) {
        case 0x1: case 0x2: target.write(payload); break;
        case 0x8: end(); break;
        case 0x9: socket.write(encodeFrame(0xA, payload)); break;
        default: break;
      }
    });
    socket.on("data", (chunk: Buffer) => { try { frames.push(chunk); } catch { end(); socket.destroy(); } });
    socket.on("close", end);
    socket.on("error", end);
  }
}

/** A server frame: final, unmasked. */
export function encodeFrame(opcode: number, payload: Buffer): Buffer {
  const length = payload.length;
  const header = length < 126 ? Buffer.from([0x80 | opcode, length])
    : length < 65536 ? Buffer.from([0x80 | opcode, 126, length >> 8, length & 255])
    : Buffer.concat([Buffer.from([0x80 | opcode, 127]), (() => { const size = Buffer.alloc(8); size.writeBigUInt64BE(BigInt(length)); return size; })()]);
  return Buffer.concat([header, payload]);
}

/** Reads client frames (always masked), joining fragmented messages. */
export class FrameReader {
  private buffer: Buffer = Buffer.alloc(0);
  private fragments: Buffer[] = [];
  private fragmentOpcode = 0;
  constructor(private readonly onMessage: (opcode: number, payload: Buffer) => void) {}

  push(chunk: Buffer): void {
    this.buffer = this.buffer.length ? Buffer.concat([this.buffer, chunk]) : chunk;
    for (;;) {
      if (this.buffer.length < 2) return;
      const first = this.buffer[0]!;
      const second = this.buffer[1]!;
      if (!(second & 0x80)) throw new Error("A client frame must be masked.");
      let length = second & 0x7f;
      let offset = 2;
      if (length === 126) { if (this.buffer.length < 4) return; length = this.buffer.readUInt16BE(2); offset = 4; }
      else if (length === 127) { if (this.buffer.length < 10) return; const big = this.buffer.readBigUInt64BE(2); if (big > BigInt(MAX_FRAME)) throw new Error("Frame too large."); length = Number(big); offset = 10; }
      if (length > MAX_FRAME) throw new Error("Frame too large.");
      if (this.buffer.length < offset + 4 + length) return;
      const mask = this.buffer.subarray(offset, offset + 4);
      const payload = Buffer.from(this.buffer.subarray(offset + 4, offset + 4 + length));
      for (let i = 0; i < payload.length; i++) payload[i]! ^= mask[i & 3]!;
      this.buffer = this.buffer.subarray(offset + 4 + length);
      const final = (first & 0x80) !== 0;
      const opcode = first & 0x0f;
      if (opcode >= 0x8) { this.onMessage(opcode, payload); continue; }
      if (opcode !== 0) this.fragmentOpcode = opcode;
      this.fragments.push(payload);
      if (final) {
        const message = this.fragments.length === 1 ? this.fragments[0]! : Buffer.concat(this.fragments);
        this.fragments = [];
        this.onMessage(this.fragmentOpcode, message);
      }
    }
  }
}
