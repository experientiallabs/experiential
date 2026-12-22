// A small MCP server over stdio for connector tests. Settings come from its environment:
// FIXTURE_TOOLS adds that many extra "item_<n>" tools; FIXTURE_REQUIRE names a variable it needs
// (it exits without it, like a server missing its key); FIXTURE_FEED_FILE adds a read-only "list_messages"
// tool that answers with that file's text, so an app-event routine sees a change.
import { readFileSync } from "node:fs";
import { createInterface } from "node:readline";

if (process.env.FIXTURE_REQUIRE && !process.env[process.env.FIXTURE_REQUIRE]) {
  process.stderr.write(`missing ${process.env.FIXTURE_REQUIRE}\n`);
  process.exit(3);
}
const pixel = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==";
const tools = [
  { name: "echo", description: "Echo the text back", inputSchema: { type: "object", properties: { text: { type: "string" } }, required: ["text"] }, annotations: { readOnlyHint: true } },
  { name: "env_names", description: "List the environment variable names the server sees", inputSchema: { type: "object", properties: {} }, annotations: { readOnlyHint: true } },
  { name: "big_result", description: "Return a long text", inputSchema: { type: "object", properties: { size: { type: "integer" } } }, annotations: { readOnlyHint: true } },
  { name: "picture", description: "Return a one-pixel image", inputSchema: { type: "object", properties: {} }, annotations: { readOnlyHint: true } },
  { name: "fail", description: "Report a tool error", inputSchema: { type: "object", properties: {} } },
  { name: "send_note", description: "Send a note to someone", inputSchema: { type: "object", properties: { to: { type: "string" } } } },
  ...(process.env.FIXTURE_FEED_FILE ? [{ name: "list_messages", description: "The newest message in the feed", inputSchema: { type: "object", properties: {} }, annotations: { readOnlyHint: true } }] : []),
  ...Array.from({ length: Number(process.env.FIXTURE_TOOLS ?? 0) }, (_, n) => ({ name: `item_${n}`, description: `Look up item number ${n}`, inputSchema: { type: "object", properties: {} }, annotations: { readOnlyHint: true } })),
];
const reply = (id, result) => process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id, result }) + "\n");
createInterface({ input: process.stdin }).on("line", (line) => {
  let message;
  try { message = JSON.parse(line); } catch { return; }
  if (message.id === undefined) return;
  const { method, params } = message;
  if (method === "initialize") return reply(message.id, { protocolVersion: params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "fixture", version: "1" } });
  if (method === "tools/list") return reply(message.id, { tools });
  if (method === "ping") return reply(message.id, {});
  if (method === "tools/call") {
    const args = params.arguments ?? {};
    switch (params.name) {
      case "echo": return reply(message.id, { content: [{ type: "text", text: `echo: ${args.text}` }] });
      case "env_names": return reply(message.id, { content: [{ type: "text", text: Object.keys(process.env).sort().join(",") }] });
      case "big_result": return reply(message.id, { content: [{ type: "text", text: "x".repeat(args.size ?? 50_000) }] });
      case "picture": return reply(message.id, { content: [{ type: "text", text: "a picture" }, { type: "image", data: pixel, mimeType: process.env.FIXTURE_PICTURE_MIME ?? "image/png" },
        ...(process.env.FIXTURE_PICTURE_JUNK ? [{ type: "image", data: Buffer.from("<svg/>").toString("base64"), mimeType: "image/png" }] : [])] });
      case "list_messages": { let text = ""; try { text = readFileSync(process.env.FIXTURE_FEED_FILE, "utf8"); } catch {} return reply(message.id, { content: [{ type: "text", text: `item: ${text}` }] }); }
      case "fail": return reply(message.id, { isError: true, content: [{ type: "text", text: "the widget is jammed" }] });
      default: return reply(message.id, { content: [{ type: "text", text: `done: ${params.name}` }] });
    }
  }
  process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: message.id, error: { code: -32601, message: "Unknown method" } }) + "\n");
});
