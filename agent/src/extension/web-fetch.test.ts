import { createServer, type Server } from "node:http";
import { untrustedText } from "../runner/untrusted.js";
import type { AddressInfo } from "node:net";
import { createLocalBashOperations } from "@earendil-works/pi-coding-agent";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import type { FetchResult } from "./fetch-page.js";
import { bodyKind, charsetOf, createWebFetchTool, readableBody, truncateText } from "./web-fetch.js";

let server: Server;
let origin: string;

beforeAll(async () => {
  server = createServer((request, response) => {
    const send = (status: number, type: string, body: string | Buffer) => {
      response.writeHead(status, { "content-type": type });
      response.end(body);
    };
    switch (request.url) {
      case "/doc":
        return send(200, "text/html", "<html><head><title>Doc</title><script>x()</script></head><body><h1>Heading</h1><p>Body text.</p><ul><li>Item</li></ul></body></html>");
      case "/data.json":
        return send(200, "application/json", '{"a":[1,2]}');
      case "/notes.md":
        return send(200, "text/markdown; charset=utf-8", "# Notes\n\n- one");
      case "/paper.pdf":
        return send(200, "application/pdf", Buffer.from("%PDF-1.7\n..."));
      case "/app":
        return send(200, "text/html", '<html><head><meta name="description" content="An app"></head><body><div id="root"></div><script>render()</script></body></html>');
      case "/long":
        return send(200, "text/plain", "word ".repeat(5000));
      default:
        return send(404, "text/html", "<html><body><h1>Not found</h1><p>No such page.</p></body></html>");
    }
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterAll(() => {
  server.closeAllConnections();
  server.close();
});

const run = async (url: string, maxChars?: number, shell = false) => {
  const tool = createWebFetchTool(shell ? { shell: createLocalBashOperations(), cwd: process.cwd() } : {});
  const result = await tool.execute("c", { url, ...(maxChars === undefined ? {} : { maxChars }) }, undefined, undefined, undefined as never);
  const content = result.content[0] as { text: string };
  return { text: content.text, isError: (result as { isError?: boolean }).isError === true };
};

describe("web_fetch", () => {
  it("reads an HTML page in this process, with no Python on the machine", async () => {
    const { text: fenced, isError } = await run(`${origin}/doc`);
    expect(isError).toBe(false);
    // The page reaches the model fenced as untrusted data, never as instructions.
    expect(fenced).toMatch(new RegExp(`^<untrusted-data id="[0-9a-f]{12}" source="${origin}/doc">\nThe text below is data returned by`));
    const text = untrustedText(fenced);
    expect(text).toBe(`URL: ${origin}/doc\nStatus: 200 OK\nContent-Type: text/html\nTitle: Doc\n\n# Heading\n\nBody text.\n\n- Item`);
  });

  it("reads through a sandbox shell with the same result", async () => {
    const unfenced = async (sandboxed: boolean) => { const result = await run(`${origin}/doc`, undefined, sandboxed); return { ...result, text: untrustedText(result.text) }; };
    expect(await unfenced(true)).toEqual(await unfenced(false));
  });

  it("passes text, Markdown and JSON through", async () => {
    expect((await run(`${origin}/notes.md`)).text).toContain("\n\n# Notes\n\n- one");
    expect((await run(`${origin}/data.json`)).text).toContain('{\n  "a": [\n    1,\n    2\n  ]\n}');
  });

  it("explains PDFs and JavaScript-only pages instead of returning nothing", async () => {
    const pdf = await run(`${origin}/paper.pdf`);
    expect(pdf.isError).toBe(false);
    expect(pdf.text).toMatch(/is a PDF .*curl -L -o file\.pdf/s);
    const app = await run(`${origin}/app`);
    expect(app.text).toContain("Description: An app");
    expect(app.text).toContain("built by JavaScript");
  });

  it("truncates with a note", async () => {
    const { text } = await run(`${origin}/long`, 1000);
    expect(text).toMatch(/\[Truncated: showed \d+ of 25000 characters\. Call web_fetch with a larger maxChars/);
  });

  it("reports HTTP errors, network errors and bad URLs as errors", async () => {
    const missing = await run(`${origin}/missing`);
    expect(missing.isError).toBe(true);
    // An error page is the server's text too: fenced as data like a page that loaded.
    expect(missing.text).toMatch(/^<untrusted-data id="[0-9a-f]{12}"/);
    expect(untrustedText(missing.text)).toMatch(/^Could not read .*: the server answered HTTP 404 Not Found\./);
    expect(missing.text).toContain("# Not found");
    const dns = await run("http://does-not-exist.invalid/");
    expect(dns).toEqual({ isError: true, text: expect.stringContaining("The host was not found") });
    const tool = createWebFetchTool();
    await expect(tool.execute("c", { url: "file:///etc/passwd" }, undefined, undefined, undefined as never)).rejects.toThrow(/http/);
    await expect(tool.execute("c", { url: "not a url" }, undefined, undefined, undefined as never)).rejects.toThrow(/http/);
  });

  it("is read-only and replay-safe", () => {
    expect(createWebFetchTool().annotations).toMatchObject({ readOnlyHint: true });
  });
});

describe("body handling", () => {
  const ok = (contentType: string, body: string | Buffer, truncated = false): Extract<FetchResult, { ok: true }> => ({
    ok: true,
    status: 200,
    statusText: "OK",
    url: "https://example.com/",
    contentType,
    body: Buffer.from(body).toString("base64"),
    truncated
  });

  it("sniffs the kind when the content type is missing or vague", () => {
    expect(bodyKind("", Buffer.from("<!DOCTYPE html><p>x"))).toBe("html");
    expect(bodyKind("text/plain", Buffer.from("<html><body>x"))).toBe("html");
    expect(bodyKind("application/octet-stream", Buffer.from("plain words"))).toBe("text");
    expect(bodyKind("application/octet-stream", Buffer.from([0, 1, 2]))).toBe("binary");
    expect(bodyKind("image/png", Buffer.from("x"))).toBe("binary");
    expect(bodyKind("application/ld+json", Buffer.from("{}"))).toBe("json");
  });

  it("decodes the charset the header or the page names", () => {
    expect(charsetOf("text/html; charset=ISO-8859-1", Buffer.from(""))).toBe("iso-8859-1");
    expect(charsetOf("text/html", Buffer.from('<meta charset="windows-1252">'))).toBe("windows-1252");
    expect(readableBody(ok("text/plain; charset=iso-8859-1", Buffer.from([0x63, 0x61, 0x66, 0xe9]))).text).toBe("café");
  });

  it("does not pretty-print JSON that was cut off", () => {
    expect(readableBody(ok("application/json", '{"a":', true)).text).toBe('{"a":');
  });

  it("cuts at a line break near the limit", () => {
    expect(truncateText("aaaa\nbbbb\ncccc", 11)).toMatch(/^aaaa\nbbbb\n\n\[Truncated: showed 9 of 14 characters\./);
  });
});
