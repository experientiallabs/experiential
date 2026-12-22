import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { createLocalBashOperations } from "@earendil-works/pi-coding-agent";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { type FetchLimits, type FetchResult, fetchPage, parseFetchOutput, sandboxFetchCommand, shellQuote } from "./fetch-page.js";

const limits: FetchLimits = { timeoutMs: 5_000, maxRedirects: 3, maxBytes: 64, userAgent: "test-agent/1" };

let server: Server;
let origin: string;
const seen: Record<string, string | undefined> = {};

beforeAll(async () => {
  server = createServer((request, response) => {
    seen.userAgent = request.headers["user-agent"];
    seen.accept = request.headers.accept;
    switch (request.url) {
      case "/page":
        response.writeHead(200, { "content-type": "text/html; charset=utf-8" });
        response.end("<p>hello</p>");
        return;
      case "/big":
        response.writeHead(200, { "content-type": "text/plain" });
        response.end("x".repeat(1000));
        return;
      case "/exact":
        response.writeHead(200, { "content-type": "text/plain" });
        response.end("y".repeat(64));
        return;
      case "/redirect":
        response.writeHead(302, { location: "/page" });
        response.end();
        return;
      case "/loop":
        response.writeHead(301, { location: "/loop" });
        response.end();
        return;
      case "/file":
        response.writeHead(302, { location: "file:///etc/passwd" });
        response.end();
        return;
      case "/slow":
        setTimeout(() => response.end("late"), 2_000);
        return;
      default:
        response.writeHead(404, { "content-type": "text/plain" });
        response.end("missing");
    }
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterAll(() => {
  server.closeAllConnections();
  server.close();
});

const bodyOf = (result: FetchResult) => (result.ok ? Buffer.from(result.body, "base64").toString("utf8") : undefined);

describe("fetchPage", () => {
  it("reads a page with the user agent and accept headers", async () => {
    const result = await fetchPage(`${origin}/page`, limits);
    expect(result).toMatchObject({ ok: true, status: 200, url: `${origin}/page`, contentType: "text/html; charset=utf-8", truncated: false });
    expect(bodyOf(result)).toBe("<p>hello</p>");
    expect(seen.userAgent).toBe("test-agent/1");
    expect(seen.accept).toContain("text/html");
  });

  it("follows redirects up to the limit and only to http(s)", async () => {
    expect(await fetchPage(`${origin}/redirect`, limits)).toMatchObject({ ok: true, url: `${origin}/page` });
    expect(await fetchPage(`${origin}/loop`, limits)).toMatchObject({ ok: false, kind: "redirects" });
    expect(await fetchPage(`${origin}/file`, limits)).toMatchObject({ ok: false, kind: "redirects" });
  });

  it("caps the body and says whether anything was dropped", async () => {
    const big = await fetchPage(`${origin}/big`, limits);
    expect(big).toMatchObject({ ok: true, truncated: true });
    expect(bodyOf(big)).toHaveLength(64);
    expect(await fetchPage(`${origin}/exact`, limits)).toMatchObject({ ok: true, truncated: false });
  });

  it("returns error statuses as answers", async () => {
    expect(await fetchPage(`${origin}/nope`, limits)).toMatchObject({ ok: true, status: 404 });
  });

  it("classifies timeouts, cancellations, refused connections and unknown hosts", async () => {
    expect(await fetchPage(`${origin}/slow`, { ...limits, timeoutMs: 200 })).toMatchObject({ ok: false, kind: "timeout" });
    const controller = new AbortController();
    const pending = fetchPage(`${origin}/slow`, limits, controller.signal);
    controller.abort();
    expect(await pending).toMatchObject({ ok: false, kind: "aborted" });
    const closed = createServer();
    await new Promise<void>((resolve) => closed.listen(0, "127.0.0.1", resolve));
    const port = (closed.address() as AddressInfo).port;
    await new Promise<void>((resolve) => closed.close(() => resolve()));
    expect(await fetchPage(`http://127.0.0.1:${port}/`, limits)).toMatchObject({ ok: false, kind: "refused" });
    expect(await fetchPage("http://does-not-exist.invalid/", limits)).toMatchObject({ ok: false, kind: "dns" });
  });
});

describe("the sandbox fetch program", () => {
  it("runs fetchPage in a node child through a shell and returns its answer", async () => {
    const chunks: Buffer[] = [];
    const { exitCode } = await createLocalBashOperations().exec(sandboxFetchCommand(`${origin}/redirect`, limits), process.cwd(), {
      onData: (data) => chunks.push(data),
      timeout: 20
    });
    const result = parseFetchOutput(Buffer.concat(chunks).toString("utf8"), exitCode);
    expect(result).toMatchObject({ ok: true, status: 200, url: `${origin}/page` });
    expect(bodyOf(result)).toBe("<p>hello</p>");
  });

  it("quotes the URL for the shell", () => {
    expect(shellQuote("it's")).toBe("'it'\\''s'");
    expect(sandboxFetchCommand("https://a.example/?q='x'", limits, "/opt/node")).toMatch(/^'\/opt\/node' -e '.*' 'https:\/\/a\.example\/\?q='\\''x'\\''' '\{.*\}'$/s);
  });

  it("reports output that is not the program's answer", () => {
    expect(parseFetchOutput("bash: node: command not found", 127)).toMatchObject({ ok: false, kind: "network", message: expect.stringContaining("exit 127") });
  });
});
