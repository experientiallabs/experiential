import { randomBytes } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join, posix } from "node:path";
import { workspaceFile } from "../storage.js";
import { APP_ID, type LocalAppStore } from "./local-apps.js";

/**
 * The `crew-app:` scheme: every page a bot built is served from its own origin, never from the app's.
 *
 * - `app-<id>-v<n>`: a saved app's version, from its own folder.
 * - `pre-<token>`: a live preview of a page in a chat's folder (read on each request).
 * - `page-<hash>`: a page a bot showed in the chat (`crew_show_page`), copied when shown.
 * - `mcp-<token>`: a connector's app UI resource, held in memory.
 *
 * Each response carries a policy that allows the page's own files and inline code and nothing from
 * the network.
 */
export const LOCAL_APP_SCHEME = "crew-app";
export const LOCAL_APP_CSP = "default-src 'self' 'unsafe-inline' data: blob:; base-uri 'none'; form-action 'none'; object-src 'none'";

const TYPES: Record<string, string> = {
  html: "text/html; charset=utf-8", htm: "text/html; charset=utf-8", css: "text/css; charset=utf-8", js: "text/javascript; charset=utf-8", mjs: "text/javascript; charset=utf-8",
  json: "application/json", svg: "image/svg+xml", png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", gif: "image/gif", webp: "image/webp", ico: "image/x-icon",
  woff: "font/woff", woff2: "font/woff2", ttf: "font/ttf", otf: "font/otf", txt: "text/plain; charset=utf-8", md: "text/plain; charset=utf-8", csv: "text/plain; charset=utf-8",
  mp3: "audio/mpeg", wav: "audio/wav", mp4: "video/mp4", webm: "video/webm", wasm: "application/wasm",
};
export const contentTypeOf = (path: string) => TYPES[/\.([a-z0-9]+)$/i.exec(path)?.[1]?.toLowerCase() ?? ""] ?? "application/octet-stream";

const notFound = () => new Response("This file is not part of the app.", { status: 404, headers: { "content-type": "text/plain; charset=utf-8" } });
function page(bytes: Uint8Array, path: string): Response {
  return new Response(new Uint8Array(bytes), { headers: { "content-type": contentTypeOf(path), "Content-Security-Policy": LOCAL_APP_CSP, "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store" } });
}

/** A request path as a relative file path, or null when it tries to leave the app. */
export function requestPath(pathname: string): string | null {
  let decoded: string;
  try { decoded = decodeURIComponent(pathname); } catch { return null; }
  const path = posix.normalize(decoded.replace(/^\/+/, ""));
  if (!path || path === "." || path.startsWith("../") || path === ".." || path.includes("\0")) return null;
  return path;
}

/** A connector app's HTML and the address it was read from. */
export interface ChatAppResource { html: string; uri: string }

export class LocalAppServer {
  private store: LocalAppStore | null = null;
  private pagesRoot: string | null = null;
  private readonly previews = new Map<string, { workspace: string }>();
  private readonly resources = new Map<string, ChatAppResource>();

  attach(store: LocalAppStore, pagesRoot: string): void { this.store = store; this.pagesRoot = pagesRoot; }

  /** A preview origin for a chat's folder; the same folder keeps its origin for the app's lifetime. */
  previewHost(workspace: string): string {
    for (const [token, entry] of this.previews) if (entry.workspace === workspace) return `pre-${token}`;
    const token = randomBytes(8).toString("hex");
    this.previews.set(token, { workspace });
    return `pre-${token}`;
  }
  /** Holds a connector app's HTML and returns its origin. */
  resourceHost(resource: ChatAppResource): string {
    const token = randomBytes(8).toString("hex");
    this.resources.set(token, resource);
    return `mcp-${token}`;
  }
  resource(host: string): ChatAppResource | undefined { return this.resources.get(host.replace(/^mcp-/, "")); }

  /** `crew-app://<host>/<path>`; only hosts in `allowed` (when given) are served. */
  async respond(url: string, allowed?: (host: string) => boolean): Promise<Response> {
    let parsed: URL;
    try { parsed = new URL(url); } catch { return notFound(); }
    const host = parsed.hostname;
    if (parsed.protocol !== `${LOCAL_APP_SCHEME}:` || (allowed && !allowed(host))) return notFound();
    const path = requestPath(parsed.pathname);
    try {
      const version = /^app-([0-9a-f]{16})-v(\d{1,6})$/.exec(host);
      if (version && this.store && path) {
        const app = await this.store.get(version[1]);
        const entry = app.versions.find((item) => item.n === Number(version[2]));
        if (!entry?.files.includes(path)) return notFound();
        return page(await readFile(join(this.store.versionFolder(app.id, entry.n), ...path.split("/"))), path);
      }
      const preview = /^pre-([0-9a-f]{16})$/.exec(host);
      if (preview && path) {
        const entry = this.previews.get(preview[1]!);
        if (!entry) return notFound();
        return page(await readFile(await workspaceFile(entry.workspace, path)), path);
      }
      const shown = /^page-([0-9a-f]{32})$/.exec(host);
      if (shown && path && this.pagesRoot) return page(await readFile(join(this.pagesRoot, shown[1]!, ...path.split("/"))), path);
      const resource = /^mcp-([0-9a-f]{16})$/.exec(host);
      if (resource) {
        const held = this.resources.get(resource[1]!);
        if (!held || (path !== null && path !== "index.html")) return notFound();
        return page(new TextEncoder().encode(held.html), "index.html");
      }
    } catch { return notFound(); }
    return notFound();
  }
}

/** The app's one server: the feature attaches its store, Electron's protocol handlers ask it. */
export const localAppServer = new LocalAppServer();
export const isAppHost = (host: string, id: string) => APP_ID.test(id) && new RegExp(`^app-${id}-v\\d{1,6}$`).test(host);
