// A small calendar MCP server over stdio for the meeting-calendar test: one read-only list_events
// tool whose answer holds a meeting with a video link that started a minute ago.
import { createInterface } from "node:readline";

const tools = [{ name: "list_events", description: "List calendar events", inputSchema: { type: "object", properties: { timeMin: { type: "string" }, timeMax: { type: "string" } } }, annotations: { readOnlyHint: true } }];
const reply = (id, result) => process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id, result }) + "\n");
createInterface({ input: process.stdin }).on("line", (line) => {
  let message;
  try { message = JSON.parse(line); } catch { return; }
  if (message.id === undefined) return;
  const { method, params } = message;
  if (method === "initialize") return reply(message.id, { protocolVersion: params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "calendar", version: "1" } });
  if (method === "tools/list") return reply(message.id, { tools });
  if (method === "ping") return reply(message.id, {});
  if (method === "tools/call") {
    const start = new Date(Date.now() - 60_000).toISOString();
    return reply(message.id, { content: [{ type: "text", text: JSON.stringify({ items: [{ summary: "Weekly standup", start: { dateTime: start }, hangoutLink: "https://meet.google.com/abc-defg-hij" }] }) }] });
  }
  process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: message.id, error: { code: -32601, message: "Unknown method" } }) + "\n");
});
