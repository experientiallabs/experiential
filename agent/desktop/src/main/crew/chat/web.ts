import { randomBytes } from "node:crypto";
import { writeFile } from "node:fs/promises";
import { basename } from "node:path";
import type { GithubRefInfo } from "../../../crew-chat-web-types.js";
import type { ChatPart } from "./parts.js";

/** What the web part needs from the app. */
export interface WebDeps {
  openExternal(url: string): Promise<void>;
  /** A save dialog for any file type; null when the user cancels. Without it, Save is refused. */
  saveFileAs?(defaultName: string): Promise<string | null>;
  /** Puts PNG bytes on the system clipboard as a picture. Without it, Copy image is refused. */
  copyImage?(png: Buffer): Promise<void>;
  /**
   * The GitHub connector's access token, or null when GitHub is not connected. Without it, issue and
   * pull request lookups answer null and make no request.
   */
  githubToken?(): Promise<string | null>;
  /** Serves HTML previews on their own origin (`exp-code://preview/<token>`). Without it, previewHtml is refused. */
  previews?: HtmlPreviews;
  /** For tests: the fetch used for remote images and GitHub lookups. */
  fetch?: typeof fetch;
  /** For tests: the clock used to expire cached GitHub misses. */
  now?(): number;
}

export const IMAGE_BYTES = 10 * 1024 * 1024;
export const IMAGE_TIMEOUT_MS = 15_000;
const SAVE_CHARS = 20 * 1024 * 1024;

/** An https URL with a host and no credentials, or an error saying why not. */
export function httpsUrl(value: unknown): URL {
  if (typeof value !== "string" || value.length > 8192) throw new Error("That link is not valid.");
  let url: URL;
  try { url = new URL(value.trim()); } catch { throw new Error("That link is not valid."); }
  if (url.protocol !== "https:" || !url.hostname) throw new Error("Only https links can be opened.");
  if (url.username || url.password) throw new Error("Links with a user name or password are not opened.");
  return url;
}

/** A file name safe to offer in a save dialog. */
export function saveName(value: unknown): string {
  const raw = typeof value === "string" ? basename(value.replace(/\\/g, "/")) : "";
  const cleaned = raw.replace(/[\p{Cc}\p{Cf}<>:"/\\|?*]/gu, "_").replace(/^\.+/, "").trim().slice(-120);
  return cleaned || "snippet.txt";
}

async function readCapped(response: Response, limit: number): Promise<Uint8Array> {
  const declared = Number(response.headers.get("content-length") ?? "");
  if (Number.isFinite(declared) && declared > limit) throw new Error("The image is larger than 10 MB.");
  if (!response.body) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > limit) { await reader.cancel(); throw new Error("The image is larger than 10 MB."); }
    chunks.push(value);
  }
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
  return bytes;
}

/** Fetches one https image as a data URL: image types only, at most 10 MB, 15 seconds. */
export async function loadImageData(value: unknown, fetcher: typeof fetch = fetch): Promise<string> {
  const url = httpsUrl(value);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), IMAGE_TIMEOUT_MS);
  try {
    let response: Response;
    try {
      response = await fetcher(url.href, { signal: controller.signal, redirect: "follow", credentials: "omit", headers: { accept: "image/*" } });
    } catch {
      throw new Error(controller.signal.aborted ? "The image took too long to load." : "The image could not be loaded.");
    }
    if (response.url && !response.url.startsWith("https://")) throw new Error("The image was redirected away from https.");
    if (!response.ok) throw new Error(`The image could not be loaded (HTTP ${response.status}).`);
    const type = (response.headers.get("content-type") ?? "").split(";")[0]!.trim().toLowerCase();
    if (!/^image\/[a-z0-9.+-]+$/.test(type)) throw new Error("That link is not an image.");
    let bytes: Uint8Array;
    try { bytes = await readCapped(response, IMAGE_BYTES); } catch (error) {
      if (controller.signal.aborted) throw new Error("The image took too long to load.");
      throw error;
    }
    return `data:${type};base64,${Buffer.from(bytes).toString("base64")}`;
  } finally {
    clearTimeout(timer);
  }
}

export const GITHUB_TIMEOUT_MS = 8_000;
/** How many GitHub lookups are remembered; the oldest is dropped first. */
export const GITHUB_CACHE_SIZE = 500;
/** A failed lookup is asked again after this long. Issue or pull request never changes, so hits do not expire. */
export const GITHUB_MISS_MS = 5 * 60_000;

/** A checked `owner/repo#number`, or an error. */
export function githubRefArgs(owner: unknown, repo: unknown, number: unknown): { owner: string; repo: string; number: number } {
  if (typeof owner !== "string" || !/^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$/.test(owner)) throw new Error("That GitHub owner is not valid.");
  if (typeof repo !== "string" || !/^[A-Za-z0-9._-]{1,100}$/.test(repo) || repo === "." || repo === "..") throw new Error("That GitHub repository is not valid.");
  if (typeof number !== "number" || !Number.isSafeInteger(number) || number < 1 || number > 1e9) throw new Error("That issue number is not valid.");
  return { owner, repo, number };
}

/** Reads GitHub's issue response: a `pull_request` key marks a pull request. Null when the shape is unexpected. */
export function githubRefInfo(body: unknown): GithubRefInfo | null {
  if (!body || typeof body !== "object") return null;
  const value = body as { title?: unknown; state?: unknown; pull_request?: { merged_at?: unknown } | null };
  if (typeof value.title !== "string" || (value.state !== "open" && value.state !== "closed")) return null;
  const pull = value.pull_request !== undefined && value.pull_request !== null;
  const merged = pull && typeof value.pull_request?.merged_at === "string";
  return { kind: pull ? "pull" : "issue", title: value.title.replace(/[\p{Cc}\p{Cf}]/gu, " ").trim().slice(0, 200), state: merged ? "merged" : value.state };
}

/** Asks GitHub whether a number is an issue or a pull request. Null on any failure. */
export async function fetchGithubRef(ref: { owner: string; repo: string; number: number }, token: string, fetcher: typeof fetch = fetch): Promise<GithubRefInfo | null> {
  const url = `https://api.github.com/repos/${encodeURIComponent(ref.owner)}/${encodeURIComponent(ref.repo)}/issues/${ref.number}`;
  try {
    const response = await fetcher(url, {
      signal: AbortSignal.timeout(GITHUB_TIMEOUT_MS), redirect: "error", credentials: "omit",
      headers: { accept: "application/vnd.github+json", authorization: `Bearer ${token}`, "x-github-api-version": "2022-11-28" },
    });
    if (!response.ok) return null;
    return githubRefInfo(await response.json());
  } catch {
    return null;
  }
}

/** The origin HTML previews are served from; the window's `frame-src` allows exactly this. */
export const PREVIEW_ORIGIN = "exp-code://preview";
/** The policy of a served preview: no scripts, no network, inline styles and data: images only, sandboxed. */
export const PREVIEW_POLICY = "default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; frame-ancestors exp-code://app; sandbox";
export const PREVIEW_CHARS = 2 * 1024 * 1024;
const PREVIEW_COUNT = 20;
const PREVIEW_TTL_MS = 30 * 60_000;

/**
 * HTML pages a reply previews, kept in memory and served on their own origin. A frame of the app's
 * own document would inherit the window's policy, which blocks the page's inline styles; a page
 * served here carries its own stricter policy instead. Tokens are random; the newest 20 are kept
 * for 30 minutes.
 */
export class HtmlPreviews {
  private pages = new Map<string, { html: string; at: number }>();
  constructor(private now: () => number = Date.now) {}

  /** Keeps `html` and returns the URL that serves it. */
  put(html: unknown): string {
    if (typeof html !== "string") throw new Error("There is nothing to preview.");
    if (html.length > PREVIEW_CHARS) throw new Error("This page is too large to preview.");
    this.prune();
    const token = randomBytes(16).toString("hex");
    this.pages.set(token, { html, at: this.now() });
    while (this.pages.size > PREVIEW_COUNT) this.pages.delete(this.pages.keys().next().value!);
    return `${PREVIEW_ORIGIN}/${token}`;
  }

  /** The protocol response for `exp-code://preview/<token>`: the page with its policy, or 404. */
  response(request: { method: string; url: string }): Response {
    const url = new URL(request.url);
    const token = /^\/([0-9a-f]{32})$/.exec(url.pathname)?.[1];
    this.prune();
    const page = token && request.method === "GET" ? this.pages.get(token) : undefined;
    if (!page) return new Response("Not found", { status: 404, headers: { "content-type": "text/plain" } });
    const body = page.html.replace(/<meta\b[^>]*http-equiv\s*=\s*["']?\s*refresh\b[^>]*>/gi, "");
    return new Response(body, { headers: {
      "content-type": "text/html; charset=utf-8", "Content-Security-Policy": PREVIEW_POLICY,
      "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
    } });
  }

  private prune() {
    const oldest = this.now() - PREVIEW_TTL_MS;
    for (const [token, page] of this.pages) if (page.at < oldest) this.pages.delete(token);
  }
}

/** Links and remote images in replies (`WebApi` in crew-chat-web-types.ts). */
export function webPart(deps: WebDeps): ChatPart {
  const refs = new Map<string, { info: GithubRefInfo | null; at: number }>();
  const now = deps.now ?? Date.now;
  return {
    handlers: {
      openLink: async (_ctx, url) => { await deps.openExternal(httpsUrl(url).href); },
      loadImage: async (_ctx, url) => loadImageData(url, deps.fetch ?? fetch),
      saveText: async (_ctx, name, text) => {
        if (typeof text !== "string") throw new Error("There is nothing to save.");
        if (text.length > SAVE_CHARS) throw new Error("This is too large to save.");
        if (!deps.saveFileAs) throw new Error("Saving files is not available here.");
        const path = await deps.saveFileAs(saveName(name));
        if (!path) return null;
        await writeFile(path, text, { mode: 0o600 });
        return path;
      },
      copyImage: async (_ctx, url) => {
        const match = typeof url === "string" ? /^data:image\/png;base64,([A-Za-z0-9+/=]+)$/.exec(url) : null;
        if (!match) throw new Error("Only a PNG picture can be copied.");
        const png = Buffer.from(match[1]!, "base64");
        if (png.length > IMAGE_BYTES) throw new Error("This picture is too large to copy.");
        if (!deps.copyImage) throw new Error("Copying pictures is not available here.");
        await deps.copyImage(png);
      },
      previewHtml: async (_ctx, html) => {
        if (!deps.previews) throw new Error("Previews are not available here.");
        return deps.previews.put(html);
      },
      githubRef: async (_ctx, owner, repo, number) => {
        const ref = githubRefArgs(owner, repo, number);
        const key = `${ref.owner}/${ref.repo}#${ref.number}`.toLowerCase();
        const cached = refs.get(key);
        if (cached && (cached.info || now() - cached.at < GITHUB_MISS_MS)) return cached.info;
        const token = deps.githubToken ? await deps.githubToken().catch(() => null) : null;
        if (!token) return null;
        const info = await fetchGithubRef(ref, token, deps.fetch ?? fetch);
        refs.delete(key);
        refs.set(key, { info, at: now() });
        if (refs.size > GITHUB_CACHE_SIZE) refs.delete(refs.keys().next().value!);
        return info;
      },
    },
  };
}
