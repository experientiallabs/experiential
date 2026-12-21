import { lstat, mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { MEDIA_OUTPUT_DIR, sniffMime } from "../../../src/media/files.js";
import type { ToolMedia } from "../../../src/runner/protocol.js";

/** The picture types the chat shows from a tool (the ones models read too). */
const SHOWN = new Set(["image/png", "image/jpeg", "image/gif", "image/webp"]);

/**
 * The pictures a connector returned as the model receives them: each labeled with the type its bytes
 * show, not the type the server named, and one whose bytes are not a supported picture dropped. The
 * runner passes on only supported types, so a mislabeled picture would otherwise reach the chat but
 * not the model.
 */
export function modelImages(images: readonly { data: string; mimeType: string }[]): { data: string; mimeType: string }[] {
  return images.flatMap(image => {
    const sniffed = sniffMime(Buffer.from(image.data, "base64"));
    return sniffed && SHOWN.has(sniffed.mime) ? [{ data: image.data, mimeType: sniffed.mime }] : [];
  });
}

/**
 * Saves the pictures a connector returned into the chat's working folder (`generated/`), so the chat
 * shows them like a generated image. Each is checked by its bytes, not by the type the server named;
 * one that is not a picture is skipped. Returns the media entries for the tool's result.
 */
export async function saveToolImages(workDir: string, label: string, images: readonly { data: string; mimeType: string }[], source: string, now = Date.now()): Promise<ToolMedia[]> {
  const media: ToolMedia[] = [];
  const stem = `${label.replace(/[^\w-]+/g, "_").slice(0, 60)}-${now.toString(36)}`;
  for (const [index, image] of images.entries()) {
    const bytes = Buffer.from(image.data, "base64");
    const sniffed = sniffMime(bytes);
    if (!sniffed || !SHOWN.has(sniffed.mime)) continue;
    const path = `${MEDIA_OUTPUT_DIR}/${stem}${index ? `-${index + 1}` : ""}.${sniffed.ext}`;
    await mkdir(join(workDir, MEDIA_OUTPUT_DIR), { recursive: true });
    // A link in its place (made by a command in the chat) could point outside the folder: save nothing there.
    if (!(await lstat(join(workDir, MEDIA_OUTPUT_DIR))).isDirectory()) break;
    // `wx`: never replace a file the person or a bot already has there.
    try { await writeFile(join(workDir, path), bytes, { flag: "wx" }); } catch { continue; }
    media.push({ kind: "image", path, mimeType: sniffed.mime, bytes: bytes.byteLength, model: source });
  }
  return media;
}
