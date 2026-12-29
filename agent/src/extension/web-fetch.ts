/**
 * `web_fetch`: read a web page's main text.
 *
 * Runs on Node alone (no Python, no system packages): the request is Node's `fetch` with a
 * deadline, a redirect limit and a size cap (fetch-page.ts), and HTML becomes light Markdown in
 * this process (html-text.ts). Without a sandbox (the CLI, the desktop app) the request is made in
 * this process, as the user who runs exp-code would make it with curl. With a sandbox account (the
 * website's runner) the request is made by a `node` child run through that account's shell, so it
 * leaves as the unprivileged account with the sandbox's network, never from the root runner.
 */

import { type BashOperations, defineTool } from "@earendil-works/pi-coding-agent";
import { untrustedData } from "../runner/untrusted.js";
import { Type } from "typebox";
import { EXP_CODE_VERSION } from "../version.js";
import { type FetchLimits, type FetchResult, fetchPage, parseFetchOutput, sandboxFetchCommand } from "./fetch-page.js";
import { htmlToText } from "./html-text.js";

export interface WebFetchOptions {
  /**
   * The sandbox account's shell operations: the request then runs as that account. Leave unset
   * to fetch in this process (the CLI and the desktop app, where the shell is the user's own).
   */
  shell?: BashOperations;
  /** Working directory for the sandbox fetch process; defaults to the session's working directory. */
  cwd?: string;
  /** The in-process fetch (tests). */
  fetchPage?: typeof fetchPage;
}

const fetchSchema = Type.Object({
  url: Type.String({ description: "The http(s) URL to read" }),
  maxChars: Type.Optional(Type.Number({ description: "Most characters of page text to return (default 20000, at most 100000)" }))
});

export const FETCH_LIMITS: FetchLimits = {
  timeoutMs: 30_000,
  maxRedirects: 10,
  maxBytes: 5 * 1024 * 1024,
  userAgent: `Mozilla/5.0 (compatible; exp-code/${EXP_CODE_VERSION}; +https://experientiallabs.ai)`
};
const DEFAULT_CHARS = 20_000;
const MAX_CHARS = 100_000;
/** Seconds the sandbox shell gives the child beyond the request deadline (Node's start-up). */
const SANDBOX_GRACE_SECONDS = 15;
/** Page text shown under an HTTP error status. */
const ERROR_PAGE_CHARS = 1500;

/** The charset a response names in its header or, for HTML, in its first bytes. */
export function charsetOf(contentType: string, head: Buffer): string {
  const fromHeader = /charset\s*=\s*"?([\w.:-]+)/i.exec(contentType)?.[1];
  if (fromHeader) return fromHeader.toLowerCase();
  const fromMeta = /<meta[^>]+charset\s*=\s*["']?([\w.:-]+)/i.exec(head.subarray(0, 2048).toString("latin1"))?.[1];
  return fromMeta?.toLowerCase() ?? "utf-8";
}

function decode(bytes: Buffer, charset: string): string {
  try {
    return new TextDecoder(charset).decode(bytes);
  } catch {
    return new TextDecoder("utf-8").decode(bytes);
  }
}

type BodyKind = "html" | "json" | "text" | "pdf" | "binary";

/** What a response body is, from its content type and, when that says little, its first bytes. */
export function bodyKind(contentType: string, bytes: Buffer): BodyKind {
  const type = contentType.split(";")[0]!.trim().toLowerCase();
  const head = bytes.subarray(0, 1024);
  if (type === "application/pdf" || head.subarray(0, 5).toString("latin1") === "%PDF-") return "pdf";
  if (type === "text/html" || type === "application/xhtml+xml") return "html";
  if (type.endsWith("/json") || type.endsWith("+json")) return "json";
  const sniffHtml = /^\s*(<!doctype html|<html[\s>]|<head[\s>]|<body[\s>])/i.test(head.toString("latin1"));
  if (type.startsWith("text/") || type.endsWith("+xml") || type.endsWith("/xml") || /javascript|ecmascript|yaml|toml|x-sh|markdown/.test(type)) {
    return type === "text/plain" && sniffHtml ? "html" : "text";
  }
  if (type === "" || type === "application/octet-stream") {
    if (sniffHtml) return "html";
    if (!head.includes(0)) return "text";
  }
  return "binary";
}

export interface ReadablePage {
  title?: string;
  text: string;
  /** Why the page has no text, when it has none. */
  note?: string;
}

/** The readable text of a fetched body. */
export function readableBody(result: Extract<FetchResult, { ok: true }>): ReadablePage {
  const bytes = Buffer.from(result.body, "base64");
  const size = `${bytes.length}${result.truncated ? "+" : ""} bytes`;
  switch (bodyKind(result.contentType, bytes)) {
    case "html": {
      const page = htmlToText(decode(bytes, charsetOf(result.contentType, bytes)), result.url);
      if (page.text !== "") return { ...(page.title ? { title: page.title } : {}), text: page.text };
      const text = page.description ? `Description: ${page.description}` : "";
      return {
        ...(page.title ? { title: page.title } : {}),
        text,
        note: "The page has no readable text in its HTML; it is probably built by JavaScript in the browser. Try web_search for the content, or another URL for it (an API, a raw .md file, a printable version)."
      };
    }
    case "json": {
      const raw = decode(bytes, charsetOf(result.contentType, bytes));
      try {
        return { text: result.truncated ? raw : JSON.stringify(JSON.parse(raw), null, 2) };
      } catch {
        return { text: raw };
      }
    }
    case "text":
      return { text: decode(bytes, charsetOf(result.contentType, bytes)) };
    case "pdf":
      return {
        text: "",
        note: `This URL is a PDF (${size}). web_fetch reads web pages and text, not PDFs. Save it with bash (curl -L -o file.pdf '<url>') and read it with a PDF tool (pdftotext, or Python's pypdf).`
      };
    case "binary":
      return {
        text: "",
        note: `This URL is not text (${result.contentType || "unknown type"}, ${size}). To save the file, use bash: curl -L -o <file> '<url>'.`
      };
  }
}

/** Cut text to `limit` characters with a note saying how much is left. */
export function truncateText(text: string, limit: number): string {
  if (text.length <= limit) return text;
  const cut = text.lastIndexOf("\n", limit) > limit * 0.8 ? text.lastIndexOf("\n", limit) : limit;
  return `${text.slice(0, cut)}\n\n[Truncated: showed ${cut} of ${text.length} characters.${limit < MAX_CHARS ? ` Call web_fetch with a larger maxChars (up to ${MAX_CHARS}) to read more.` : ""}]`;
}

const FAILURE_HINTS: Record<Extract<FetchResult, { ok: false }>["kind"], string> = {
  timeout: "The site did not answer in time",
  dns: "The host was not found (check the URL)",
  refused: "The server is not accepting connections",
  tls: "The secure connection failed",
  redirects: "The URL redirects too much",
  aborted: "Cancelled",
  network: "The request failed"
};

export function createWebFetchTool(options: WebFetchOptions = {}) {
  const fetchInProcess = options.fetchPage ?? fetchPage;
  return defineTool({
    name: "web_fetch",
    label: "Read page",
    description:
      "Read a web page (or a plain-text, Markdown or JSON URL) and return its main text as Markdown, with headings, links and code blocks. Use it to read sources found with web_search or links the user gives you. To save a file from the web (a PDF, an image, a CSV), use bash with curl instead.",
    promptSnippet: "Read the text of a web page",
    parameters: fetchSchema,
    annotations: { readOnlyHint: true, openWorldHint: true },
    async execute(_toolCallId, { url, maxChars }, signal, _onUpdate, ctx) {
      let parsed: URL;
      try {
        parsed = new URL(url);
      } catch {
        throw new Error("web_fetch needs an http(s) URL.");
      }
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") throw new Error("web_fetch needs an http(s) URL.");
      const limit = Math.min(Math.max(1000, Math.floor(maxChars ?? DEFAULT_CHARS)), MAX_CHARS);

      let result: FetchResult;
      if (options.shell === undefined) {
        result = await fetchInProcess(parsed.href, FETCH_LIMITS, signal);
      } else {
        const chunks: Buffer[] = [];
        const { exitCode } = await options.shell.exec(sandboxFetchCommand(parsed.href, FETCH_LIMITS), options.cwd ?? ctx?.cwd ?? process.cwd(), {
          onData: (data) => chunks.push(data),
          signal,
          timeout: FETCH_LIMITS.timeoutMs / 1000 + SANDBOX_GRACE_SECONDS
        });
        result = parseFetchOutput(Buffer.concat(chunks).toString("utf8"), exitCode);
      }

      if (!result.ok) {
        return { content: [{ type: "text", text: `Could not read ${url}: ${FAILURE_HINTS[result.kind]} (${result.message}).` }], details: { url }, isError: true };
      }
      const page = readableBody(result);
      const success = result.status >= 200 && result.status < 300;
      const header = [
        `URL: ${result.url}`,
        `Status: ${result.status}${result.statusText ? ` ${result.statusText}` : ""}`,
        `Content-Type: ${result.contentType || "unknown"}`,
        ...(page.title ? [`Title: ${page.title}`] : [])
      ].join("\n");
      const body = truncateText(page.text, success ? limit : Math.min(limit, ERROR_PAGE_CHARS));
      const parts = [header, ...(body ? [body] : []), ...(page.note ? [page.note] : [])];
      if (result.truncated && success) parts.push(`[The response was larger than ${FETCH_LIMITS.maxBytes / (1024 * 1024)} MB; only its start was read.]`);
      if (!success) {
        const text = `Could not read ${url}: the server answered HTTP ${result.status}${result.statusText ? ` ${result.statusText}` : ""}.\n\n${parts.join("\n\n")}`;
        return { content: [{ type: "text", text: untrustedData(result.url, text) }], details: { url, status: result.status }, isError: true };
      }
      return { content: [{ type: "text", text: untrustedData(result.url, parts.join("\n\n")) }], details: { url, status: result.status } };
    }
  });
}
