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

const TOKEN = `ect_0123456789ab_${"m".repeat(43)}`;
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
        const open = request.method === "pair" || request.token === TOKEN;
        const handler = open ? fake.handlers[request.method] : undefined;
        if (handler === undefined) {
          write({ error: { code: open ? "invalid" : "unauthorized", message: "Refused." } });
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
  await writeFile(join(share, "control.json"), JSON.stringify({ protocol: 2, socket, pid: 1, version: "9.9.9" }));
  fake.close = async () => {
    await new Promise<void>((resolve) => server.close(() => resolve()));
    await rm(dataDir, { recursive: true, force: true });
  };
  return fake;
}

const HANDLERS: Record<string, Handler> = {
  health: () => ({ protocol: 2, version: "9.9.9", signedIn: true, models: 3, bots: 1, channels: 0, running: 0, headless: false }),
  list: () => ({ bots: [{ id: "b1", name: "Nova", role: "Researcher", model: "m", color: "blue", working: false, unread: 0, paused: false }], channels: [] }),
  send: () => ({ target: bot, runId: "r1", status: "started" }),
  wait: () => ({ target: bot, status: "complete", runId: "r1", turn: { runId: "r1", at: 0, prompt: "", reply: "echo: hello", tools: [], status: "complete", credits: null }, parts: [{ agent: "orin", status: "complete" }] }),
  "bots.create": (params) => ({ bot: { name: params.name, model: "m" } })
};

/** An MCP client talking to the server in this process. */
async function inProcessClient(dataDir: string, env: NodeJS.ProcessEnv = { EXP_CODE_CREW_TOKEN: TOKEN }): Promise<{ client: McpClient; stopped: Promise<void> }> {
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
      "get_system_health", "list_bots", "list_channels", "list_available_models", "get_bot_messages", "get_channel_messages", "send_bot_message", "send_channel_message",
      "list_bot_conversations", "wait_for_conversation", "interrupt_conversation", "search_messages", "create_bot", "update_bot_profile", "set_bot_model", "create_channel", "update_channel", "export_crew_file"
    ]);
    expect(tools.find((tool) => tool.name === "export_crew_file")?.annotations?.readOnlyHint).toBe(true);
    expect(tools.find((tool) => tool.name === "send_bot_message")?.annotations).toMatchObject({ readOnlyHint: false, openWorldHint: true });
    expect(tools.find((tool) => tool.name === "interrupt_conversation")?.annotations?.destructiveHint).toBe(true);
    const sent = await client.callTool("send_bot_message", { bot_id: "Nova", text: "hello", send_id: "retry-0001" });
    expect(sent.isError).toBeUndefined();
    expect(textOf(sent)).toContain("Sent to Nova (run r1)");
    expect(fake.requests.at(-1)?.params).toEqual({ target: "Nova", kind: "bot", text: "hello", sendId: "retry-0001" });
    const waited = await client.callTool("wait_for_conversation", { target_type: "bot", target_id: "Nova", run_id: "r1" });
    expect(textOf(waited)).toBe("Status: complete (run r1). Nova replied.\nTeammates: orin complete.\n\necho: hello");
    expect(fake.requests.at(-1)?.params).toEqual({ target: "Nova", kind: "bot", timeoutMs: 30_000, onInput: "exit", runId: "r1" });
    expect(textOf(await client.callTool("create_bot", { name: "Kit" }))).toContain('"name": "Kit"');
    expect((await client.callTool("create_bot", { name: "Kit", permissions: "all" })).isError).toBe(true);
    const bots = JSON.parse(textOf(await client.callTool("list_bots", {}))) as { name: string }[];
    expect(bots[0]?.name).toBe("Nova");
    await client.close();
  });

  it("answers needs_input, refusals, bad arguments and a closed app as tool errors", async () => {
    const { client } = await inProcessClient(fake.dataDir, { EXP_CODE_CREW_MCP_TIMEOUT_MS: "5000", EXP_CODE_CREW_TOKEN: TOKEN });
    fake.handlers.wait = () => ({ target: bot, status: "needs_input", runId: "r2", turn: null, approval: { tool: "bash", provider: "Shell" } });
    const waiting = await client.callTool("wait_for_conversation", { target_type: "bot", target_id: "Nova", timeout_seconds: 60 });
    expect(waiting.isError).toBeUndefined();
    expect(textOf(waiting)).toContain("approval to use bash (Shell)");
    expect(textOf(waiting)).toContain("answers it in the Crew app");
    expect(fake.requests.at(-1)?.params.timeoutMs).toBe(5000);
    fake.handlers.send = () => {
      throw Object.assign(new Error("Nova is already working."), { code: "busy" });
    };
    const busy = await client.callTool("send_bot_message", { bot_id: "Nova", text: "go" });
    expect(busy.isError).toBe(true);
    expect(textOf(busy)).toBe("Nova is already working.");
    const tooLong = await client.callTool("send_bot_message", { bot_id: "Nova", text: "x".repeat(32_001) });
    expect(tooLong.isError).toBe(true);
    const before = fake.requests.length;
    expect((await client.callTool("get_bot_messages", { bot_id: "Nova", limit: 201 })).isError).toBe(true);
    expect(fake.requests).toHaveLength(before);
    await expect(client.callTool("delete_bot", {})).rejects.toThrow(/Unknown tool/);
    await expect(client.request("resources/list")).rejects.toThrow(/Method not found/);
    await fake.close();
    const gone = await client.callTool("get_system_health", {});
    expect(gone.isError).toBe(true);
    expect(textOf(gone)).toContain("exp-code crew open");
    // The server itself stays up.
    await client.ping();
    await client.close();
    fake = await startFakeCrew({ ...HANDLERS });
  });

  it("says how to sign in without a key, and refuses a saved key inside a bot's run", async () => {
    const { client } = await inProcessClient(fake.dataDir, { EXP_CODE_HOME: join(fake.dataDir, "home") });
    const none = await client.callTool("list_bots", {});
    expect(none.isError).toBe(true);
    expect(textOf(none)).toContain("exp-code crew login");
    await client.close();
    fake.handlers.pair = () => { throw Object.assign(new Error("Nova may not control Crew."), { code: "forbidden" }); };
    const bot = await inProcessClient(fake.dataDir, { EXP_CODE_CREW_TOKEN: TOKEN, EXP_CODE_CREW_BOT_ID: "b1", EXP_CODE_CREW_RUN_ID: "r1" });
    expect(textOf(await bot.client.callTool("list_bots", {}))).toContain("bots allow-control");
    await bot.client.close();
  });

  it("caps the wait by EXP_CODE_CREW_MCP_TIMEOUT_MS", () => {
    expect(maxWaitMs({})).toBe(120_000);
    expect(maxWaitMs({ EXP_CODE_CREW_MCP_TIMEOUT_MS: "1000" })).toBe(1000);
    expect(maxWaitMs({ EXP_CODE_CREW_MCP_TIMEOUT_MS: "9999999" })).toBe(120_000);
    expect(maxWaitMs({ EXP_CODE_CREW_MCP_TIMEOUT_MS: "x" })).toBe(120_000);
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
    await client.connect(new StdioTransport({ command: process.execPath, args: [cli, "crew", "mcp", "--data-dir", fake.dataDir], env: { PATH: process.env.PATH ?? "", HOME: fake.dataDir, EXP_CODE_CREW_TOKEN: TOKEN } }));
    expect(client.serverInfo?.name).toBe("exp-code-crew");
    const sent = await client.callTool("send_bot_message", { bot_id: "Nova", text: "over stdio" });
    expect(textOf(sent)).toContain("Sent to Nova");
    await client.close();
  });
});
