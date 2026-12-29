import { McpConnectionClosedError, McpHttpError, parseJsonRpcMessage, type AuthProvider, type JsonRpcMessage, type McpTransport } from "@earendil-works/pi-mcp";

type Listener<T> = (value: T) => void;
export interface SseTransportOptions {
  url: string;
  headers?: Record<string, string>;
  authProvider?: AuthProvider;
  fetch?: typeof fetch;
  maxMessageBytes?: number;
}

/**
 * The older MCP "HTTP with SSE" transport: a long GET event stream that first names the endpoint to
 * POST messages to (`event: endpoint`), then carries every server message (`event: message`).
 * The endpoint must be on the same origin as the stream, so a server cannot redirect requests elsewhere.
 */
export class SseTransport implements McpTransport {
  private messageListeners = new Set<Listener<JsonRpcMessage>>();
  private errorListeners = new Set<Listener<Error>>();
  private closeListeners = new Set<() => void>();
  private controller = new AbortController();
  private endpoint: URL | undefined;
  private closed = false;
  private readonly fetcher: typeof fetch;
  constructor(private options: SseTransportOptions) { this.fetcher = options.fetch ?? fetch; }
  onMessage(listener: Listener<JsonRpcMessage>) { this.messageListeners.add(listener); return () => { this.messageListeners.delete(listener); }; }
  onError(listener: Listener<Error>) { this.errorListeners.add(listener); return () => { this.errorListeners.delete(listener); }; }
  onClose(listener: () => void) { this.closeListeners.add(listener); return () => { this.closeListeners.delete(listener); }; }

  private async headers(extra: Record<string, string>): Promise<Record<string, string>> {
    const token = await this.options.authProvider?.token();
    return { ...this.options.headers, ...extra, ...(token ? { Authorization: `Bearer ${token}` } : {}) };
  }
  /** One request, retried once after the auth provider handled a 401. */
  private async request(url: URL, init: RequestInit & { headers: Record<string, string> }): Promise<Response> {
    for (let attempt = 0; ; attempt++) {
      const response = await this.fetcher(url, { ...init, headers: await this.headers(init.headers), redirect: "error" });
      if (response.status === 401 && attempt === 0 && this.options.authProvider?.onUnauthorized) {
        await this.options.authProvider.onUnauthorized({ response, serverUrl: new URL(this.options.url), fetch: this.fetcher });
        continue;
      }
      return response;
    }
  }

  async start(): Promise<void> {
    const response = await this.request(new URL(this.options.url), { method: "GET", headers: { Accept: "text/event-stream" }, signal: this.controller.signal });
    if (!response.ok || !response.body) throw new McpHttpError(response.status, `The server answered HTTP ${response.status}.`, await response.text().catch(() => ""));
    let resolveEndpoint!: () => void, rejectEndpoint!: (error: Error) => void;
    const ready = new Promise<void>((resolve, reject) => { resolveEndpoint = resolve; rejectEndpoint = reject; });
    void this.read(response.body, () => resolveEndpoint()).then(
      () => { rejectEndpoint(new Error("The server closed its event stream before naming its message endpoint.")); void this.close(); },
      (error: Error) => { rejectEndpoint(error); if (!this.closed) this.emitError(error); void this.close(); });
    const timer = setTimeout(() => rejectEndpoint(new Error("The server did not name its message endpoint in time.")), 30_000);
    try { await ready; } finally { clearTimeout(timer); }
  }

  private async read(body: ReadableStream<Uint8Array>, ready: () => void): Promise<void> {
    const decoder = new TextDecoder();
    const limit = this.options.maxMessageBytes ?? 2_000_000;
    let buffer = "", event = "", data: string[] = [];
    // eventSize bounds the data lines of the event being read; afterCr marks a line that ended in a
    // CR at the very end of a chunk, so an LF opening the next chunk completes that CRLF.
    let eventSize = 0, afterCr = false;
    const dispatch = () => {
      const text = data.join("\n");
      const kind = event || "message";
      event = ""; data = []; eventSize = 0;
      if (!text) return;
      if (kind === "endpoint") {
        const target = new URL(text, this.options.url);
        if (target.origin !== new URL(this.options.url).origin) throw new Error("The server named a message endpoint on another address.");
        this.endpoint = target;
        ready();
        return;
      }
      if (kind !== "message") return;
      let parsed: unknown;
      try { parsed = JSON.parse(text); } catch { this.emitError(new Error("The server sent a message that is not JSON.")); return; }
      for (const item of Array.isArray(parsed) ? parsed : [parsed]) {
        try { const message = parseJsonRpcMessage(item); for (const listener of this.messageListeners) listener(message); }
        catch (error) { this.emitError(error as Error); }
      }
    };
    for await (const chunk of body as unknown as AsyncIterable<Uint8Array>) {
      buffer += decoder.decode(chunk, { stream: true });
      if (afterCr && buffer.length > 0) { if (buffer.startsWith("\n")) buffer = buffer.slice(1); afterCr = false; }
      let newline: number;
      while ((newline = buffer.search(/\r\n|\r|\n/)) >= 0) {
        const line = buffer.slice(0, newline);
        if (line.length > limit) throw new Error("The server sent a message larger than the size limit.");
        const crlf = buffer.startsWith("\r\n", newline);
        afterCr = !crlf && buffer[newline] === "\r" && newline === buffer.length - 1;
        buffer = buffer.slice(newline + (crlf ? 2 : 1));
        if (line === "") { dispatch(); continue; }
        if (line.startsWith(":")) continue;
        const colon = line.indexOf(":");
        const field = colon < 0 ? line : line.slice(0, colon);
        const value = colon < 0 ? "" : line.slice(colon + 1).replace(/^ /, "");
        if (field === "event") event = value;
        else if (field === "data") {
          eventSize += value.length + 1;
          if (eventSize > limit) throw new Error("The server sent a message larger than the size limit.");
          data.push(value);
        }
      }
      // Complete lines are handled; what is left is the unfinished line of the current event.
      if (eventSize + buffer.length > limit) throw new Error("The server sent a message larger than the size limit.");
    }
  }

  async send(message: JsonRpcMessage): Promise<void> {
    if (this.closed || !this.endpoint) throw new McpConnectionClosedError();
    const response = await this.request(this.endpoint, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(message), signal: this.controller.signal });
    if (!response.ok) throw new McpHttpError(response.status, `The server answered HTTP ${response.status}.`, await response.text().catch(() => ""));
    await response.body?.cancel().catch(() => {});
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    this.controller.abort();
    for (const listener of this.closeListeners) listener();
  }
  private emitError(error: Error) { for (const listener of this.errorListeners) listener(error); }
}
