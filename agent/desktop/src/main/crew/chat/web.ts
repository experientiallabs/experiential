import { writeFile } from "node:fs/promises";
import { basename } from "node:path";
import type { ChatPart } from "./parts.js";

/** What the web part needs from the app. */
export interface WebDeps {
  openExternal(url: string): Promise<void>;
  /** A save dialog for any file type; null when the user cancels. Without it, Save is refused. */
  saveFileAs?(defaultName: string): Promise<string | null>;
  /** For tests: the fetch used for remote images. */
  fetch?: typeof fetch;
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

/** Links and remote images in replies (`WebApi` in crew-chat-web-types.ts). */
export function webPart(deps: WebDeps): ChatPart {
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
    },
  };
}
