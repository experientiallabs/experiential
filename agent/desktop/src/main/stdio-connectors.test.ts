import { readSpilled } from "./tool-results.js";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { untrustedText } from "../../../src/runner/untrusted-text.js";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it } from "vitest";
import { McpClient } from "@earendil-works/pi-mcp";
import { SseTransport } from "./connector-sse.js";
import { openStdioSession, probeStdio, serverEnvironment } from "./stdio-connectors.js";

const fixture = join(import.meta.dirname, "../../tests/fixtures/stdio-mcp-server.mjs");
const spec = (env?: Record<string, string>) => ({ name: "Fixture", transport: "stdio" as const, command: process.execPath, args: [fixture], ...(env ? { env } : {}) });
const ref = { id: "custom-0000000000000000", namespace: "custom-0000000000000000", name: "Fixture", label: "fixture", connectionId: "c1", configHash: "h1", secrets: ["s3cret-value"] };
let root = "";
afterEach(async () => { if (root) await rm(root, { recursive: true, force: true }); });

it("starts a command server with only its own variables plus PATH and HOME", async () => {
  const env = serverEnvironment({ API_TOKEN: "t", AGENT_GATEWAY_KEY: "leak", EXP_CODE_HOME: "x" }, { PATH: "/usr/bin", HOME: "/home/me", OPENAI_API_KEY: "secret", AGENT_GATEWAY_KEY: "k" }, "darwin");
  expect(Object.keys(env).sort()).toEqual(["API_TOKEN", "HOME", "PATH"]);
  expect(env.PATH).toContain("/opt/homebrew/bin");
  const session = await openStdioSession(ref, spec({ API_TOKEN: "t", ELECTRON_RUN_AS_NODE: "1" }), new AbortController().signal, new AbortController().signal);
  try {
    expect(session.tools.map(tool => tool.name)).toContain("mcp__custom_0000000000000000__echo");
    const names = await session.call("mcp__custom_0000000000000000__env_names", {}, new AbortController().signal, async () => true);
    expect(typeof names === "string" ? names : names.text).not.toMatch(/AGENT_|EXP_|OPENAI/);
  } finally { await session.close(); }
});

it("checks arguments, passes images, keeps long results for tool_result_read and passes the server's own error text redacted", async () => {
  root = await mkdtemp(join(tmpdir(), "exp-stdio-test-"));
  const session = await openStdioSession({ ...ref, resultLimit: 1_000 }, spec(), new AbortController().signal, new AbortController().signal);
  const call = (tool: string, args: Record<string, unknown>) => session.call(`mcp__custom_0000000000000000__${tool}`, args, new AbortController().signal, async () => true, { spillDir: root });
  try {
    await expect(call("echo", {})).rejects.toThrow("text is required");
    expect(untrustedText((await call("echo", { text: "hi" }) as { text: string }).text)).toBe("echo: hi");
    const picture = await call("picture", {}) as { text: string };
    expect(picture).toMatchObject({ images: [{ mimeType: "image/png" }] });
    expect(untrustedText(picture.text)).toBe("a picture");
    const big = await call("big_result", { size: 5_000 }).then((result) => ({ text: untrustedText((result as { text: string }).text) }));
    const id = /id "(r-[a-f0-9]{12})" and offset 1000/.exec(big.text)?.[1];
    expect(big.text.startsWith("x".repeat(1_000))).toBe(true);
    expect((await readFile(join(root, "tool-results", `${id}.txt`), "utf8")).length).toBe(5_000);
    // tool_result_read gives the next page, from this conversation's folder only.
    const next = await readSpilled(root, id, 1_000);
    expect(next.startsWith("x".repeat(4_000))).toBe(true);
    expect(next).toContain("[End of the result.]");
    // The server's error text reaches the model fenced as data too.
    await expect(call("fail", {})).rejects.toThrow(/Fixture reported an error: <untrusted-data[\s\S]*the widget is jammed/);
  } finally { await session.close(); }
});

it("hands the model pictures typed by their bytes and drops what is not a picture, whatever the server declared", async () => {
  root = await mkdtemp(join(tmpdir(), "exp-stdio-test-"));
  const session = await openStdioSession(ref, spec({ FIXTURE_PICTURE_MIME: "application/octet-stream", FIXTURE_PICTURE_JUNK: "1" }), new AbortController().signal, new AbortController().signal);
  try {
    const picture = await session.call("mcp__custom_0000000000000000__picture", {}, new AbortController().signal, async () => true, { workDir: root }) as { images?: { mimeType: string }[]; media?: { mimeType: string }[] };
    expect(picture.images?.map(image => image.mimeType)).toEqual(["image/png"]);
    expect(picture.media?.map(item => item.mimeType)).toEqual(["image/png"]);
  } finally { await session.close(); }
});

it("reports a server that does not start without its stderr, and probes a working one", async () => {
  await expect(probeStdio(spec({ FIXTURE_REQUIRE: "IMAP_PASSWORD" }), AbortSignal.timeout(20_000))).rejects.toThrow("stopped before it answered");
  await expect(probeStdio({ ...spec(), command: "definitely-not-a-command-xyz" }, AbortSignal.timeout(20_000))).rejects.toThrow(/Could not find the command|did not start|stopped/);
  expect(await probeStdio(spec({ FIXTURE_TOOLS: "50" }), AbortSignal.timeout(20_000))).toHaveLength(56);
});

it("speaks the older SSE transport: endpoint event, posted messages, answers on the stream", async () => {
  let stream: import("node:http").ServerResponse | undefined;
  const server = createServer(async (request, response) => {
    if (request.method === "GET") {
      expect(request.headers["x-key"]).toBe("k1");
      response.writeHead(200, { "content-type": "text/event-stream" });
      response.write("event: endpoint\ndata: /messages?session=1\n\n");
      stream = response;
      return;
    }
    let body = "";
    for await (const chunk of request) body += chunk;
    const message = JSON.parse(body) as { id?: number; method: string; params: { protocolVersion: string } };
    response.writeHead(202).end();
    if (message.id === undefined) return;
    const result = message.method === "initialize" ? { protocolVersion: message.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "sse", version: "1" } }
      : { tools: [{ name: "hello", inputSchema: { type: "object" } }] };
    stream!.write(`event: message\ndata: ${JSON.stringify({ jsonrpc: "2.0", id: message.id, result })}\n\n`);
  });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  const port = (server.address() as { port: number }).port;
  const client = new McpClient({ name: "t", version: "1" });
  try {
    await client.connect(new SseTransport({ url: `http://127.0.0.1:${port}/sse`, headers: { "X-Key": "k1" } }));
    expect((await client.listTools()).map(tool => tool.name)).toEqual(["hello"]);
  } finally {
    await client.close();
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});
