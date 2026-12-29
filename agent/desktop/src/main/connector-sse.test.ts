import { describe, expect, it } from "vitest";
import type { JsonRpcMessage } from "@earendil-works/pi-mcp";
import { SseTransport } from "./connector-sse.js";

const URL_BASE = "http://127.0.0.1:9/sse";

/** A fetch whose GET answers an event stream delivered in exactly these chunks, then stays open. */
function streamFetch(chunks: string[]): typeof fetch {
  return (async () => {
    const encoder = new TextEncoder();
    const body = new ReadableStream<Uint8Array>({
      start(controller) { for (const chunk of chunks) controller.enqueue(encoder.encode(chunk)); },
    });
    return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
  }) as typeof fetch;
}

function collect(transport: SseTransport) {
  const messages: JsonRpcMessage[] = [];
  const errors: Error[] = [];
  transport.onMessage((message) => messages.push(message));
  transport.onError((error) => errors.push(error));
  return { messages, errors };
}

describe("SseTransport", () => {
  it("keeps a CRLF split across chunks as one line ending", { timeout: 3000 }, async () => {
    const message = JSON.stringify({ jsonrpc: "2.0", id: 1, result: {} });
    const transport = new SseTransport({ url: URL_BASE, fetch: streamFetch([
      "event: endpoint\r", "\ndata: /messages?session=1\r", "\n\r", "\n",
      "event: message\r\ndata: ", `${message}\r`, "\n\r\n",
    ]) });
    const { messages, errors } = collect(transport);
    await transport.start();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(errors).toEqual([]);
    expect(messages).toEqual([{ jsonrpc: "2.0", id: 1, result: {} }]);
    await transport.close();
  });

  it("rejects an event whose data lines together pass the size limit", async () => {
    const line = `data: ${"x".repeat(60)}\n`;
    const transport = new SseTransport({ url: URL_BASE, maxMessageBytes: 100, fetch: streamFetch([
      "event: endpoint\ndata: /messages\n\n", "event: message\n", line, line, line, "\n",
    ]) });
    const { errors } = collect(transport);
    await transport.start();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(errors.map((error) => error.message)).toEqual(["The server sent a message larger than the size limit."]);
  });

  it("still accepts many small events whose total passes the limit", async () => {
    const event = `event: message\ndata: ${JSON.stringify({ jsonrpc: "2.0", method: "n" })}\n\n`;
    const transport = new SseTransport({ url: URL_BASE, maxMessageBytes: 100, fetch: streamFetch([
      "event: endpoint\ndata: /messages\n\n", event, event, event, event,
    ]) });
    const { messages, errors } = collect(transport);
    await transport.start();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(errors).toEqual([]);
    expect(messages).toHaveLength(4);
    await transport.close();
  });

  it("charges a chunk's bytes only to the event they belong to", async () => {
    const message = JSON.stringify({ jsonrpc: "2.0", method: `n${"x".repeat(20)}` });
    const transport = new SseTransport({ url: URL_BASE, maxMessageBytes: 100, fetch: streamFetch([
      "event: endpoint\ndata: /messages\n\n", `data: ${message}\n`, `\ndata: ${message}\n\n`,
    ]) });
    const { messages, errors } = collect(transport);
    await transport.start();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(errors).toEqual([]);
    expect(messages).toHaveLength(2);
    await transport.close();
  });

  it("rejects a single line longer than the limit, whatever its field", async () => {
    const transport = new SseTransport({ url: URL_BASE, maxMessageBytes: 100, fetch: streamFetch([
      "event: endpoint\ndata: /messages\n\n", `: ${"x".repeat(200)}\n`,
    ]) });
    const { errors } = collect(transport);
    await transport.start();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(errors.map((error) => error.message)).toEqual(["The server sent a message larger than the size limit."]);
  });
});
