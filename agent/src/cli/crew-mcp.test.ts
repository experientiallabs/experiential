import { existsSync } from "node:fs";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { createServer, type Server } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { PassThrough } from "node:stream";
import { type CallToolResult, McpClient, PipeTransport, StdioTransport } from "@earendil-works/pi-mcp";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { CREW_MCP_TOOLS, maxWaitMs, runCrewMcpServer } from "./crew-mcp.js";

const TOKEN = "ef".repeat(32);
const bot = { kind: "bot", id: "b1", name: "Nova" };

type Handler = (params: Record<string, unknown>) => unknown;

interface FakeCrew {
  dataDir: string;
  handlers: Record<string, Handler>;
  requests: { method: string; params: Record<string, unknown> }[];
  close(): Promise<void>;
}

/** A Crew app's control socket in a temp dir; a thrown `{code}` becomes an error reply. */
async function startFakeCrew(handlers: Record<string, Handler>): Promise<FakeCrew> {
  const dataDir = await mkdtemp(join(tmpdir(), "cm-"));
  const share = join(dataDir, "crew", "share");
  await mkdir(share, { recursive: true });
  const socket = join(dataDir, "c.sock");
  const fake: FakeCrew = { dataDir, handlers, requests: [], close: async () => undefined };
  const server: Server = createServer((connection) => {
    let buffer = "";
    connection.setEncoding("utf8");
    connection.on("data", (chunk: string) => {
      buffer += chunk;
      let newline: number;
      while ((newline = buffer.indexOf("\n")) >= 0) {
        const request = JSON.parse(buffer.slice(0, newline)) as { id: number; token: unknown; method: string; params: Record<string, unknown> };
        buffer = buffer.slice(newline + 1);
        fake.requests.push({ method: request.method, params: request.params });
        const write = (value: object): void => void connection.write(`${JSON.stringify({ id: request.id, ...value })}\n`);
        const handler = request.token === TOKEN ? fake.handlers[request.method] : undefined;
        if (handler === undefined) {
          write({ error: { code: request.token === TOKEN ? "invalid" : "unauthorized", message: "Refused." } });
          continue;
        }
        Promise.resolve()
          .then(() => handler(request.params))
          .then(
            (result) => write({ result }),
            (error: { code?: string; message?: string }) => write({ error: { code: error.code ?? "failed", message: error.message ?? "failed" } })
          );
      }
    });
    connection.on("error", () => undefined);
  });
  await new Promise<void>((resolve) => server.listen(socket, resolve));
  await writeFile(join(share, "control.json"), JSON.stringify({ protocol: 1, socket, pid: 1, version: "9.9.9" }));
  await writeFile(join(share, "control-token"), JSON.stringify(TOKEN));
  fake.close = async () => {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await rm(dataDir, { recursive: true, force: true });
  };
  return fake;
}

const HANDLERS: Record<string, Handler> = {
  health: () => ({ protocol: 1, version: "9.9.9", signedIn: true, models: 3, bots: 1, channels: 0, running: 0 }),
  list: () => ({ bots: [{ id: "b1", name: "Nova", role: "Researcher", model: "m", color: "blue", working: false, unread: 0 }], channels: [] }),
  send: (params) =>
    params.wait === true
      ? { target: bot, status: "complete", runId: "r1", turn: { runId: "r1", at: 0, prompt: "", reply: `echo: ${String(params.text)}`, tools: [], status: "complete", credits: null } }
      : { target: bot, runId: "r1", status: "started" }
};

/** An MCP client talking to the server in this process. */
async function inProcessClient(dataDir: string, env: NodeJS.ProcessEnv = {}): Promise<{ client: McpClient; stopped: Promise<void> }> {
  let stopped: Promise<void> = Promise.resolve();
  const transport = new PipeTransport({
    async open(handlers) {
      const input = new PassThrough();
      const controller = new AbortController();
      stopped = runCrewMcpServer({ dataDir, env, input, output: { write: (text: string) => handlers.onStdout(Buffer.from(text)) }, signal: controller.signal });
      return {
        write: (data) => void input.write(data),
        closeStdin: () => void input.end(),
        close: () => controller.abort(),
        exited: stopped.then(() => undefined)
      };
    }
  });
  const client = new McpClient({ name: "test", version: "1", protocolVersion: "2025-06-18" });
  await client.connect(transport);
  return { client, stopped };
}

const textOf = (result: CallToolResult): string => result.content.map((block) => (block.type === "text" ? block.text : "")).join("");

let fake: FakeCrew;
beforeEach(async () => {
  fake = await startFakeCrew({ ...HANDLERS });
});
afterEach(async () => {
  await fake.close();
});

describe("crew mcp", () => {
  it("initializes, lists the tools and calls them", async () => {
    const { client } = await inProcessClient(fake.dataDir);
    expect(client.serverInfo?.name).toBe("exp-code-crew");
    const tools = await client.listTools();
    expect(tools.map((tool) => tool.name)).toEqual([
      "get_system_health", "list_bots", "list_channels", "list_models", "get_messages", "send_message", "wait_for_reply", "interrupt", "export_crew_file"
    ]);
    expect(tools.find((tool) => tool.name === "export_crew_file")?.annotations?.readOnlyHint).toBe(true);
    expect(tools.find((tool) => tool.name === "send_message")?.annotations?.readOnlyHint).toBe(false);
    const sent = await client.callTool("send_message", { target: "Nova", text: "hello" });
    expect(sent.isError).toBeUndefined();
    expect(textOf(sent)).toBe("Nova replied (run r1).\n\necho: hello");
    expect(fake.requests.at(-1)?.params).toEqual({ target: "Nova", text: "hello", wait: true, timeoutMs: 300_000, onInput: "exit" });
    const bots = JSON.parse(textOf(await client.callTool("list_bots", {}))) as { name: string }[];
    expect(bots[0]?.name).toBe("Nova");
    await client.close();
  });

  it("answers needs_input, refusals, bad arguments and a closed app as tool errors", async () => {
    const { client } = await inProcessClient(fake.dataDir, { EXP_CODE_CREW_MCP_TIMEOUT_MS: "5000" });
    fake.handlers.send = () => ({ target: bot, status: "needs_input", runId: "r2", turn: null, approval: { tool: "bash", provider: "Shell" } });
    const waiting = await client.callTool("send_message", { target: "Nova", text: "go", timeout_seconds: 60 });
    expect(waiting.isError).toBeUndefined();
    expect(textOf(waiting)).toContain("approval to use bash (Shell)");
    expect(textOf(waiting)).toContain("answers it in the Crew app");
    expect(fake.requests.at(-1)?.params.timeoutMs).toBe(5000);
    fake.handlers.send = () => {
      throw Object.assign(new Error("Nova is already working."), { code: "busy" });
    };
    const busy = await client.callTool("send_message", { target: "Nova", text: "go" });
    expect(busy.isError).toBe(true);
    expect(textOf(busy)).toBe("Nova is already working.");
    const tooLong = await client.callTool("send_message", { target: "Nova", text: "x".repeat(32_001) });
    expect(tooLong.isError).toBe(true);
    const before = fake.requests.length;
    expect((await client.callTool("get_messages", { target: "Nova", limit: 51 })).isError).toBe(true);
    expect(fake.requests).toHaveLength(before);
    await expect(client.callTool("delete_bot", {})).rejects.toThrow(/Unknown tool/);
    await expect(client.request("resources/list")).rejects.toThrow(/Method not found/);
    await fake.close();
    const gone = await client.callTool("get_system_health", {});
    expect(gone.isError).toBe(true);
    expect(textOf(gone)).toContain("Open exp-code Crew first");
    // The server itself stays up.
    await client.ping();
    await client.close();
    fake = await startFakeCrew({ ...HANDLERS });
  });

  it("caps the wait by EXP_CODE_CREW_MCP_TIMEOUT_MS", () => {
    expect(maxWaitMs({})).toBe(600_000);
    expect(maxWaitMs({ EXP_CODE_CREW_MCP_TIMEOUT_MS: "1000" })).toBe(1000);
    expect(maxWaitMs({ EXP_CODE_CREW_MCP_TIMEOUT_MS: "9999999" })).toBe(600_000);
    expect(maxWaitMs({ EXP_CODE_CREW_MCP_TIMEOUT_MS: "x" })).toBe(600_000);
  });

  it("declares annotations and a schema for every tool", () => {
    for (const tool of CREW_MCP_TOOLS) {
      expect(tool.inputSchema.type).toBe("object");
      expect(tool.annotations).toMatchObject({ readOnlyHint: expect.any(Boolean), destructiveHint: expect.any(Boolean), idempotentHint: expect.any(Boolean), openWorldHint: expect.any(Boolean) });
    }
  });

  const cli = fileURLToPath(new URL("../../dist/cli.js", import.meta.url));
  it.skipIf(!existsSync(fileURLToPath(new URL("../../dist/cli/crew-mcp.js", import.meta.url))))("runs as `exp-code crew mcp` over stdio", async () => {
    const client = new McpClient({ name: "test", version: "1" });
    await client.connect(new StdioTransport({ command: process.execPath, args: [cli, "crew", "mcp", "--data-dir", fake.dataDir], env: { PATH: process.env.PATH ?? "", HOME: fake.dataDir } }));
    expect(client.serverInfo?.name).toBe("exp-code-crew");
    const sent = await client.callTool("send_message", { target: "Nova", text: "over stdio" });
    expect(textOf(sent)).toContain("echo: over stdio");
    await client.close();
  });
});
