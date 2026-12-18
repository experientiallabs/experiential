import { randomBytes } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { connect, createServer, type Server, type Socket } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it } from "vitest";
import { encodeFrame, FrameReader, ViewerRelay } from "./relay.js";

let echo: Server;
let echoPort: number;
let pages: string;
let relay: ViewerRelay;
let port: number;
beforeEach(async () => {
  echo = createServer((socket) => socket.pipe(socket));
  await new Promise<void>((resolve) => echo.listen(0, "127.0.0.1", resolve));
  echoPort = (echo.address() as { port: number }).port;
  pages = await mkdtemp(join(tmpdir(), "relay-pages-"));
  await writeFile(join(pages, "viewer.html"), "<p>viewer</p>");
  relay = new ViewerRelay(async (target) => {
    if (target !== "exp-crew-a") throw new Error("unknown");
    const socket = connect({ host: "127.0.0.1", port: echoPort });
    await new Promise((resolve) => socket.once("connect", resolve));
    return socket;
  }, pages);
  port = await relay.start();
});
afterEach(async () => { await relay.close(); echo.close(); await rm(pages, { recursive: true, force: true }); });

/** A masked client frame, as a browser sends. */
function clientFrame(opcode: number, payload: Buffer): Buffer {
  const mask = randomBytes(4);
  const masked = Buffer.from(payload.map((byte, index) => byte ^ mask[index & 3]!));
  const length = payload.length;
  const header = length < 126 ? Buffer.from([0x80 | opcode, 0x80 | length]) : Buffer.from([0x80 | opcode, 0x80 | 126, length >> 8, length & 255]);
  return Buffer.concat([header, mask, masked]);
}

async function handshake(path: string, headers: Record<string, string> = {}): Promise<{ socket: Socket; response: string; rest: Buffer }> {
  const socket = connect({ host: "127.0.0.1", port });
  await new Promise((resolve) => socket.once("connect", resolve));
  const lines = [`GET ${path} HTTP/1.1`, `Host: 127.0.0.1:${port}`, "Upgrade: websocket", "Connection: Upgrade", `Sec-WebSocket-Key: ${randomBytes(16).toString("base64")}`,
    "Sec-WebSocket-Version: 13", "Sec-WebSocket-Protocol: binary", `Origin: http://127.0.0.1:${port}`];
  for (const [name, value] of Object.entries(headers)) { const at = lines.findIndex((line) => line.startsWith(`${name}:`)); if (at >= 0) lines[at] = `${name}: ${value}`; else lines.push(`${name}: ${value}`); }
  socket.write(`${lines.join("\r\n")}\r\n\r\n`);
  let buffer = Buffer.alloc(0);
  for (;;) {
    const chunk = await new Promise<Buffer | null>((resolve) => { socket.once("data", resolve); socket.once("close", () => resolve(null)); });
    if (!chunk) break;
    buffer = Buffer.concat([buffer, chunk]);
    const end = buffer.indexOf("\r\n\r\n");
    if (end >= 0) return { socket, response: buffer.subarray(0, end).toString(), rest: buffer.subarray(end + 4) };
  }
  return { socket, response: buffer.toString(), rest: Buffer.alloc(0) };
}

it("relays binary WebSocket frames to the target's byte stream and back", async () => {
  const token = relay.grant("exp-crew-a");
  const { socket, response } = await handshake(`/relay/${token}`);
  expect(response).toMatch(/^HTTP\/1\.1 101/);
  expect(response).toContain("Sec-WebSocket-Protocol: binary");
  const messages: Buffer[] = [];
  const reader = new UnmaskedReader((payload) => messages.push(payload));
  socket.on("data", (chunk: Buffer) => reader.push(chunk));
  const big = randomBytes(70_000);
  socket.write(clientFrame(0x2, Buffer.from("hello")));
  socket.write(clientFrame(0x2, big.subarray(0, 300)));
  await waitFor(() => Buffer.concat(messages).length >= 305);
  expect(Buffer.concat(messages).subarray(0, 5).toString()).toBe("hello");
  // A second viewer with the same token is refused while the first is connected.
  expect((await handshake(`/relay/${token}`)).response).toMatch(/^HTTP\/1\.1 409/);
  relay.revoke(token);
  await new Promise((resolve) => socket.once("close", resolve));
});

it("refuses an unknown token, another origin and another host", async () => {
  const token = relay.grant("exp-crew-a");
  expect((await handshake("/relay/not-a-real-token-at-all")).response).toMatch(/^HTTP\/1\.1 403/);
  expect((await handshake(`/relay/${token}`, { Origin: "https://evil.example" })).response).toMatch(/^HTTP\/1\.1 403/);
  expect((await handshake(`/relay/${token}`, { Host: `localhost:${port}` })).response).toMatch(/^HTTP\/1\.1 403/);
  const other = relay.grant("exp-crew-missing");
  expect((await handshake(`/relay/${other}`)).response).toMatch(/^HTTP\/1\.1 502/);
});

it("serves only the viewer's files, with a policy that allows its own WebSocket and nothing else", async () => {
  const page = await fetch(`http://127.0.0.1:${port}/viewer.html`);
  expect(page.status).toBe(200);
  expect(page.headers.get("content-security-policy")).toContain(`connect-src ws://127.0.0.1:${port};`);
  expect(page.headers.get("content-security-policy")).toContain("default-src 'none'");
  expect((await fetch(`http://127.0.0.1:${port}/../relay.test.ts`)).status).toBe(404);
  expect((await fetch(`http://127.0.0.1:${port}/viewer.js`)).status).toBe(404);
});

it("reads masked, fragmented and long client frames", () => {
  const got: [number, string][] = [];
  const reader = new FrameReader((opcode, payload) => got.push([opcode, payload.toString()]));
  const first = clientFrame(0x2, Buffer.from("ab")); first[0] = 0x02; // not final
  const second = clientFrame(0x0, Buffer.from("cd"));
  const long = clientFrame(0x2, Buffer.alloc(300, 120));
  const all = Buffer.concat([first, second, long]);
  for (let i = 0; i < all.length; i += 7) reader.push(all.subarray(i, i + 7));
  expect(got).toEqual([[2, "abcd"], [2, "x".repeat(300)]]);
  expect(() => new FrameReader(() => {}).push(encodeFrame(0x2, Buffer.from("unmasked")))).toThrow(/masked/);
});

/** Reads the relay's (unmasked) server frames. */
class UnmaskedReader {
  private buffer = Buffer.alloc(0);
  constructor(private readonly onPayload: (payload: Buffer) => void) {}
  push(chunk: Buffer) {
    this.buffer = Buffer.concat([this.buffer, chunk]);
    for (;;) {
      if (this.buffer.length < 2) return;
      let length = this.buffer[1]! & 0x7f; let offset = 2;
      if (length === 126) { if (this.buffer.length < 4) return; length = this.buffer.readUInt16BE(2); offset = 4; }
      else if (length === 127) { if (this.buffer.length < 10) return; length = Number(this.buffer.readBigUInt64BE(2)); offset = 10; }
      if (this.buffer.length < offset + length) return;
      if ((this.buffer[0]! & 0x0f) === 0x2) this.onPayload(this.buffer.subarray(offset, offset + length));
      this.buffer = this.buffer.subarray(offset + length);
    }
  }
}
async function waitFor(check: () => boolean): Promise<void> {
  for (let i = 0; i < 200 && !check(); i++) await new Promise((resolve) => setTimeout(resolve, 10));
  expect(check()).toBe(true);
}
