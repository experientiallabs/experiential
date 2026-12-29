/**
 * A scripted OpenAI-compatible gateway on loopback for tests.
 *
 * It serves `GET /v1/models` and streaming `POST /v1/chat/completions` from a queue of turns
 * (text, tool calls, reasoning, or an HTTP error), records every request body, and accepts any
 * other POST through a pluggable handler (event push and completion callback endpoints, and the
 * media surfaces: a handler may answer raw bytes, such as `/v1/audio/speech` audio).
 */

import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { catalogListing, catalogPage, catalogRow, type CatalogRow } from "./fake-catalog.js";

/** The delta field a route streams reasoning in: OpenAI-style summaries or DeepSeek-style raw text. */
export type ReasoningField = "reasoning" | "reasoning_content";

export type FakeTurn =
  | {
      text: string;
      reasoning?: string;
      reasoningField?: ReasoningField;
      delayMs?: number;
      /** The answer waits until this settles: a test decides when the turn ends instead of a timer. */
      until?: Promise<unknown>;
      cost?: number;
      byokListUsd?: number;
      listUsd?: number;
      /** `length` ends the turn as cut off at the output limit (default `stop`). */
      finishReason?: "stop" | "length";
      /** Prompt tokens the usage chunk reports (default 50). */
      promptTokens?: number;
      /** Stream the text (and reasoning), then drop the connection before the turn ends. */
      dropAfterContent?: boolean;
      /** Stream the text as these pieces (their concatenation should equal `text`), `pieceGapMs` apart. */
      pieces?: string[];
      pieceGapMs?: number;
    }
  | { calls: { name: string; arguments: Record<string, unknown> }[]; reasoning?: string; reasoningField?: ReasoningField; delayMs?: number; dropAfterContent?: boolean; cost?: number;
      /** Text the model writes before its calls in the same response. */
      lead?: string }
  | { status: number; error: string; headers?: Record<string, string> };

export interface RecordedRequest {
  method: string;
  path: string;
  headers: IncomingMessage["headers"];
  body: unknown;
}

/** A handled request's answer: JSON `body`, or `raw` bytes with their `contentType`. */
export interface PostAnswer { status: number; body?: unknown; raw?: Uint8Array; contentType?: string }

export interface FakeGateway {
  /** OpenAI-compatible root, `http://127.0.0.1:<port>/v1`. */
  baseUrl: string;
  /** Origin without `/v1`. */
  origin: string;
  /** Every request received, in order. */
  requests: RecordedRequest[];
  /** Bodies of chat completion requests, in order. */
  completions: () => Record<string, unknown>[];
  /** Replace the `GET /v1/models` entries. */
  setModels: (models: unknown[]) => void;
  /**
   * The platform catalog behind `GET /api/models` (paged, production shape) and `GET /api/v1/models`.
   * Unset, it is one chat row per `GET /v1/models` id. Build rows with `catalogRow` (fake-catalog.ts).
   */
  setCatalog: (rows: CatalogRow[], firstPage?: Record<string, unknown>, aliases?: Record<string, string>) => void;
  /** Serve a fixture at a GET endpoint (not `/api/models`: that is `setCatalog`, so its shape and paging stay real). */
  setRead: (path: string, body: unknown, status?: number) => void;
  /** Replace the queued turns. */
  script: (turns: FakeTurn[]) => void;
  /** Handle POSTs to any path other than chat completions. */
  onPost: (handler: (request: RecordedRequest) => PostAnswer) => void;
  close: () => Promise<void>;
}

async function readBody(request: IncomingMessage): Promise<unknown> {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(chunk as Buffer);
  const text = Buffer.concat(chunks).toString("utf8");
  if (text === "") return undefined;
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

function sse(response: ServerResponse, chunks: unknown[]): void {
  response.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
  for (const chunk of chunks) response.write(`data: ${JSON.stringify(chunk)}\n\n`);
  response.end("data: [DONE]\n\n");
}

function turnChunks(turn: Exclude<FakeTurn, { status: number }>, index: number): unknown[] {
  const base = { id: `chatcmpl-${index}`, object: "chat.completion.chunk", created: 0, model: "fake" };
  const chunks: unknown[] = [];
  // Reasoning streams in a few deltas ahead of the answer or the calls, as the hosted gateway does.
  if (turn.reasoning) {
    const field = turn.reasoningField ?? "reasoning";
    const words = turn.reasoning.split(/(?<= )/);
    for (const word of words) chunks.push({ ...base, choices: [{ index: 0, delta: { role: "assistant", [field]: word } }] });
  }
  if ("text" in turn) {
    for (const piece of turn.pieces ?? (turn.text !== "" ? [turn.text] : [])) chunks.push({ ...base, choices: [{ index: 0, delta: { role: "assistant", content: piece } }] });
    chunks.push({ ...base, choices: [{ index: 0, delta: {}, finish_reason: turn.finishReason ?? "stop" }] });
  } else {
    if (turn.lead) chunks.push({ ...base, choices: [{ index: 0, delta: { role: "assistant", content: turn.lead } }] });
    turn.calls.forEach((call, i) => {
      chunks.push({
        ...base,
        choices: [
          {
            index: 0,
            delta: { role: "assistant", tool_calls: [{ index: i, id: `call_${index}_${i}`, type: "function", function: { name: call.name, arguments: JSON.stringify(call.arguments) } }] }
          }
        ]
      });
    });
    chunks.push({ ...base, choices: [{ index: 0, delta: {}, finish_reason: "tool_calls" }] });
  }
  const cost = "cost" in turn && turn.cost !== undefined ? turn.cost : 0.001;
  // A turn served on the caller's own provider key: no credits charged, the provider's list price reported.
  const byok =
    "byokListUsd" in turn && turn.byokListUsd !== undefined
      ? { is_byok: true, cost_details: { upstream_inference_cost: turn.byokListUsd } }
      : "listUsd" in turn && turn.listUsd !== undefined
        ? { cost_details: { list_cost: turn.listUsd } }
        : {};
  const promptTokens = "promptTokens" in turn && turn.promptTokens !== undefined ? turn.promptTokens : 50;
  chunks.push({ ...base, choices: [], usage: { prompt_tokens: promptTokens, completion_tokens: 5, total_tokens: promptTokens + 5, cost, ...byok } });
  return chunks;
}

/** Start a fake gateway serving the given turns (more can be queued with `script`). */
export async function startFakeGateway(initial: FakeTurn[] = [], initialModels: unknown[] = [{ id: "fake-model", object: "model", created: 0, owned_by: "exp" }]): Promise<FakeGateway> {
  let turns = [...initial];
  let models = [...initialModels];
  const reads = new Map<string, { body: unknown; status: number }>();
  let catalog: { rows: CatalogRow[]; firstPage: Record<string, unknown>; aliases: Record<string, string> } | undefined;
  const derived = new Map<string, CatalogRow>();
  const catalogRows = () => catalog?.rows ?? models.flatMap((entry) => {
    const id = (entry as { id?: unknown }).id;
    if (typeof id !== "string") return [];
    // A listed model without its own row is a typical chat model: reads text and pictures, calls tools.
    if (!derived.has(id)) derived.set(id, catalogRow({ slug: id, input_modalities: ["text", "image"] }));
    return [derived.get(id)!];
  });
  let served = 0;
  const requests: RecordedRequest[] = [];
  let postHandler: (request: RecordedRequest) => PostAnswer = () => ({ status: 200, body: {} });
  const sockets = new Set<import("node:net").Socket>();

  const server: Server = createServer(async (request, response) => {
    const path = new URL(request.url ?? "/", "http://localhost").pathname;
    const recorded: RecordedRequest = { method: request.method ?? "GET", path, headers: request.headers, body: await readBody(request) };
    requests.push(recorded);
    const read = reads.get(path);
    if (recorded.method === "GET" && read) {
      response.writeHead(read.status, { "content-type": "application/json" });
      response.end(JSON.stringify(read.body));
      return;
    }
    if (recorded.method === "GET" && path === "/api/models") {
      const query = new URL(request.url ?? "/", "http://localhost").searchParams;
      const [status, body] = catalogPage(catalogRows(), query, query.get("offset") === "0" || !query.has("offset") ? catalog?.firstPage : {});
      response.writeHead(status, { "content-type": "application/json" });
      response.end(JSON.stringify(body));
      return;
    }
    if (recorded.method === "GET" && path === "/api/v1/models") {
      response.writeHead(200, { "content-type": "application/json" });
      response.end(JSON.stringify(catalogListing(catalogRows(), catalog?.aliases)));
      return;
    }
    if (recorded.method === "GET" && path === "/v1/models") {
      response.writeHead(200, { "content-type": "application/json" });
      response.end(JSON.stringify({ object: "list", data: models }));
      return;
    }
    if (recorded.method === "POST" && path === "/v1/chat/completions") {
      served += 1;
      const turn = turns.shift() ?? { text: "Done." };
      if ("until" in turn && turn.until) await turn.until;
      if ("delayMs" in turn && turn.delayMs) {
        const closed = await new Promise<boolean>((resolve) => {
          const timer = setTimeout(() => resolve(false), turn.delayMs);
          request.socket.once("close", () => {
            clearTimeout(timer);
            resolve(true);
          });
        });
        if (closed) return;
      }
      if ("status" in turn) {
        response.writeHead(turn.status, { "content-type": "application/json", ...turn.headers });
        response.end(JSON.stringify({ error: { message: turn.error, type: "invalid_request_error" } }));
        return;
      }
      if ("dropAfterContent" in turn && turn.dropAfterContent === true) {
        // The head of the stream, then the connection drops: no finish reason, no usage.
        response.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
        const chunks = turnChunks(turn, served).filter((chunk) => {
          const choice = (chunk as { choices: { finish_reason?: string }[] }).choices[0];
          return choice !== undefined && choice.finish_reason === undefined;
        });
        for (const chunk of chunks) response.write(`data: ${JSON.stringify(chunk)}\n\n`);
        setTimeout(() => response.socket?.destroy(), 20);
        return;
      }
      // A non-streaming request (a one-shot title or summary) gets the text turn as one JSON completion.
      if ((recorded.body as { stream?: unknown } | null)?.stream === false && "text" in turn) {
        response.writeHead(200, { "content-type": "application/json" });
        response.end(JSON.stringify({ id: `chatcmpl-${served}`, object: "chat.completion", created: 0, model: "fake-model",
          choices: [{ index: 0, message: { role: "assistant", content: turn.text }, finish_reason: "stop" }] }));
        return;
      }
      if ("pieceGapMs" in turn && turn.pieceGapMs) {
        // A reply that arrives over time: each piece of text a gap after the last.
        response.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
        for (const chunk of turnChunks(turn, served)) {
          if ((chunk as { choices: { delta?: { content?: string } }[] }).choices[0]?.delta?.content) await new Promise((resolve) => setTimeout(resolve, turn.pieceGapMs));
          response.write(`data: ${JSON.stringify(chunk)}\n\n`);
        }
        response.end("data: [DONE]\n\n");
        return;
      }
      sse(response, turnChunks(turn, served));
      return;
    }
    const answer = postHandler(recorded);
    if (answer.raw !== undefined) {
      response.writeHead(answer.status, { "content-type": answer.contentType ?? "application/octet-stream", "content-length": String(answer.raw.byteLength) });
      response.end(Buffer.from(answer.raw));
      return;
    }
    response.writeHead(answer.status, { "content-type": "application/json" });
    response.end(JSON.stringify(answer.body ?? {}));
  });
  server.on("connection", (socket) => {
    sockets.add(socket);
    socket.on("close", () => sockets.delete(socket));
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  const origin = `http://127.0.0.1:${port}`;
  return {
    baseUrl: `${origin}/v1`,
    origin,
    requests,
    completions: () => requests.filter((r) => r.path === "/v1/chat/completions").map((r) => r.body as Record<string, unknown>),
    setModels: (next) => {
      models = [...next];
    },
    setCatalog: (rows, firstPage = {}, aliases = {}) => { catalog = { rows: [...rows], firstPage, aliases }; },
    setRead: (path, body, status = 200) => {
      if (path === "/api/models" || path === "/api/v1/models") throw new Error(`Serve ${path} with setCatalog: its shape and paging must match production.`);
      reads.set(path, { body, status });
    },
    script: (next) => {
      turns = [...next];
    },
    onPost: (handler) => {
      postHandler = handler;
    },
    close: async () => {
      for (const socket of sockets) socket.destroy();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  };
}
