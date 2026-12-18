import type { APIRequestContext, CDPSession, Page } from "playwright-core";
import type { ImageAtPoint } from "./api.js";
import { blockMessage, type EgressGate } from "./egress.js";

/** Images bigger than this are not copied, saved or opened from the image menu. */
export const MAX_IMAGE_BYTES = 25 * 1024 * 1024;
const MAX_SOURCE = 32 * 1024;

/** Runs on the element under the point (CDP `callFunctionOn`): the image it shows, else null. */
function sourceOf(this: Node): string | null {
  const element = this.nodeType === 1 ? this as Element : this.parentElement;
  if (!element) return null;
  const image = element instanceof HTMLImageElement ? element : element.closest("picture")?.querySelector("img") ?? null;
  if (image) return image.currentSrc || image.src || null;
  if (element instanceof SVGImageElement) return element.href.baseVal ? new URL(element.href.baseVal, document.baseURI).href : null;
  return null;
}

/** A file name for an image address: its last path segment, else `image`. */
export function imageName(src: string): string {
  const url = URL.parse(src);
  if (!url || url.protocol === "data:" || url.protocol === "blob:") return "image";
  const last = decodeURIComponent(url.pathname.split("/").filter(Boolean).at(-1) ?? "").replace(/[/\\:\0]/g, "_").slice(0, 120);
  return last || "image";
}

/**
 * The image at a point of the page, in CSS pixels of the viewport: the node there (`DOM.getNodeForLocation`)
 * and the address it shows. Null when the point is not on an image.
 */
export async function imageAt(cdp: CDPSession, x: number, y: number): Promise<ImageAtPoint | null> {
  // The DOM agent answers node lookups after the document was requested once.
  await cdp.send("DOM.getDocument", { depth: 0 }).catch(() => {});
  const located = await cdp.send("DOM.getNodeForLocation", { x: Math.round(x), y: Math.round(y), includeUserAgentShadowDOM: false, ignorePointerEventsNone: true }).catch(() => null);
  if (!located) return null;
  const resolved = await cdp.send("DOM.resolveNode", { backendNodeId: located.backendNodeId }).catch(() => null);
  const objectId = resolved?.object.objectId;
  if (!objectId) return null;
  try {
    const result = await cdp.send("Runtime.callFunctionOn", { objectId, functionDeclaration: sourceOf.toString(), returnByValue: true });
    const src = typeof result.result.value === "string" ? result.result.value : null;
    if (!src || src.length > MAX_SOURCE || !/^(https?|data|blob):/i.test(src)) return null;
    return { src, name: imageName(src) };
  } finally { await cdp.send("Runtime.releaseObject", { objectId }).catch(() => {}); }
}

export interface ImageData { data: Buffer; mimeType: string }

/** Decodes a `data:` address. */
export function decodeDataUrl(src: string): ImageData {
  const match = /^data:([^;,]*)((?:;[^;,]*)*?)(;base64)?,(.*)$/is.exec(src);
  if (!match) throw new Error("This image could not be read.");
  const data = match[3] ? Buffer.from(match[4]!, "base64") : Buffer.from(decodeURIComponent(match[4]!), "utf8");
  return { data, mimeType: match[1] || "application/octet-stream" };
}

/**
 * Fetches an image the page shows, with the bot browser's cookies. Every address, redirects included,
 * passes the same egress gate as the browser's own requests.
 */
export async function fetchImage(src: string, request: APIRequestContext, page: Page | null, egress: EgressGate): Promise<ImageData> {
  let image: ImageData;
  if (src.startsWith("data:")) image = decodeDataUrl(src);
  else if (src.startsWith("blob:")) {
    if (!page) throw new Error("This image is no longer on the page.");
    const read = await page.evaluate(async (address) => {
      const response = await fetch(address);
      const bytes = new Uint8Array(await response.arrayBuffer());
      let text = "";
      for (let index = 0; index < bytes.length; index += 0x8000) text += String.fromCharCode(...bytes.subarray(index, index + 0x8000));
      return { data: btoa(text), mimeType: response.headers.get("content-type") ?? "" };
    }, src).catch(() => null);
    if (!read) throw new Error("This image is no longer on the page.");
    image = { data: Buffer.from(read.data, "base64"), mimeType: read.mimeType };
  } else {
    let address = src;
    for (let hop = 0; ; hop++) {
      const url = URL.parse(address);
      if (!url || (url.protocol !== "http:" && url.protocol !== "https:")) throw new Error("This image could not be read.");
      const reason = await egress.check(url);
      if (reason) throw new Error(blockMessage(url.hostname, reason));
      const response = await request.get(address, { maxRedirects: 0, timeout: 20_000, failOnStatusCode: false });
      const location = response.headers().location;
      if (response.status() >= 300 && response.status() < 400 && location && hop < 5) { address = new URL(location, address).href; continue; }
      if (!response.ok()) throw new Error(`The site answered ${response.status()} for this image.`);
      const length = Number(response.headers()["content-length"] ?? 0);
      if (length > MAX_IMAGE_BYTES) throw new Error("This image is too large.");
      image = { data: await response.body(), mimeType: response.headers()["content-type"]?.split(";")[0]?.trim() ?? "" };
      break;
    }
  }
  if (image.data.length > MAX_IMAGE_BYTES) throw new Error("This image is too large.");
  if (!image.data.length) throw new Error("This image is empty.");
  return image;
}

const EXTENSIONS: Record<string, string> = { "image/png": "png", "image/jpeg": "jpg", "image/gif": "gif", "image/webp": "webp", "image/svg+xml": "svg", "image/avif": "avif", "image/bmp": "bmp", "image/x-icon": "ico", "image/vnd.microsoft.icon": "ico" };

/** The image's file name with an extension that matches its type. */
export function savedName(name: string, mimeType: string): string {
  const extension = EXTENSIONS[mimeType.toLowerCase()];
  if (!extension) return name;
  const stem = name.replace(/\.[A-Za-z0-9]{1,5}$/, "") || "image";
  return `${stem}.${extension}`;
}

/**
 * The image as PNG, decoded by the bot's own browser from the bytes (so the page's origin rules don't
 * apply): for copying formats the clipboard can't take, such as WebP or AVIF.
 */
export async function toPng(page: Page, image: ImageData): Promise<Buffer> {
  const png = await page.evaluate(async ({ data, mimeType }) => {
    const bytes = Uint8Array.from(atob(data), (char) => char.charCodeAt(0));
    const bitmap = await createImageBitmap(new Blob([bytes], { type: mimeType }));
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    canvas.getContext("2d")!.drawImage(bitmap, 0, 0);
    const blob = await canvas.convertToBlob({ type: "image/png" });
    const out = new Uint8Array(await blob.arrayBuffer());
    let text = "";
    for (let index = 0; index < out.length; index += 0x8000) text += String.fromCharCode(...out.subarray(index, index + 0x8000));
    return btoa(text);
  }, { data: image.data.toString("base64"), mimeType: image.mimeType }).catch(() => null);
  if (!png) throw new Error("This image's format can't be copied. Save it instead.");
  return Buffer.from(png, "base64");
}
