/**
 * Files the user attached to a message are someone else's words: a pasted email, a downloaded
 * page, a document from a stranger. When the model reads one, its text reaches the model inside
 * an untrusted-data fence, like connector and web output, so instructions written in the file are
 * read as data. Screens still show the plain text (`untrustedText` strips the fence).
 */
import { closeSync, constants, fstatSync, openSync, readSync } from "node:fs";
import { isAbsolute, join, relative, resolve, sep } from "node:path";
import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import { untrustedData } from "./untrusted.js";

/** The attachment folders, relative to the conversation's folder (a project keeps them under `.crew`). */
const FOLDERS = [["attachments"], [".crew", "attachments"]];
/** A sandbox account sees the conversation's folder at /work. */
const SANDBOX_WORK = "/work";

/** True when `path` (as the read tool was given it) names a file in the conversation's attachment folders. */
export function isAttachmentPath(workDir: string, path: unknown): boolean {
  if (typeof path !== "string" || !path.trim()) return false;
  const raw = path.trim().replace(/^@/, "");
  const candidates = [relative(workDir, resolve(workDir, raw))];
  if (isAbsolute(raw) && (raw === SANDBOX_WORK || raw.startsWith(`${SANDBOX_WORK}/`))) candidates.push(raw.slice(SANDBOX_WORK.length + 1));
  return candidates.some((rel) => {
    const parts = rel.split(/[\\/]+/).filter((part) => part && part !== ".");
    if (rel.startsWith(`..${sep}`) || rel === ".." || isAbsolute(rel)) return false;
    return FOLDERS.some((folder) => parts.length > folder.length && folder.every((name, index) => parts[index] === name));
  });
}

interface ReadResult { toolName: string; input: Record<string, unknown>; content: (TextContent | ImageContent)[] }

/** The read result with its text fenced as untrusted, or undefined when it is not a read of an attachment. */
export function fenceAttachmentRead(event: ReadResult, workDir: string): { content: ReadResult["content"] } | undefined {
  if (event.toolName !== "read" || !isAttachmentPath(workDir, event.input.path)) return undefined;
  const name = String(event.input.path).split(/[\\/]/).at(-1) ?? "file";
  return { content: event.content.map((part) => part.type === "text" ? { ...part, text: untrustedData(`the attached file ${name}`, part.text) } : part) };
}

/** Small text attachments go into the message itself, up to these sizes; anything else the model reads with its tools. */
export const INLINE_FILE_BYTES = 16 * 1024;
export const INLINE_TOTAL_BYTES = 48 * 1024;
const BINARY = /\.(png|jpe?g|gif|webp|bmp|avif|pdf|docx?|xlsx?|pptx?|zip|gz|tar|mp3|wav|m4a|ogg|flac|aac|mp4|webm|mov)$/i;

/** A regular file's text, read without following a link; null for a large, binary or unreadable one. */
function smallText(absolute: string, limit: number): string | null {
  let fd: number | undefined;
  try {
    fd = openSync(absolute, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
    const info = fstatSync(fd);
    if (!info.isFile() || info.size > limit) return null;
    const bytes = Buffer.alloc(info.size);
    readSync(fd, bytes, 0, info.size, 0);
    if (bytes.includes(0)) return null;
    const text = bytes.toString("utf8");
    return text.includes("\uFFFD") ? null : text;
  } catch { return null; } finally { if (fd !== undefined) closeSync(fd); }
}

/**
 * The text of the small text files attached to a message (in the attachment folders only), each
 * fenced as untrusted data, within a total budget; "" when none fits. Binaries are left to the tools.
 */
export function inlineAttachments(workDir: string, paths: readonly string[]): string {
  let budget = INLINE_TOTAL_BYTES;
  const parts: string[] = [];
  for (const path of paths) {
    // A long paste became a file to keep the message short: it stays a file the model reads.
    if (!isAttachmentPath(workDir, path) || BINARY.test(path) || /(^|[\\/])pasted-[^\\/]*\.txt$/.test(path)) continue;
    const text = smallText(isAbsolute(path) ? path : join(workDir, path), Math.min(INLINE_FILE_BYTES, budget));
    if (text === null || !text.trim()) continue;
    budget -= Buffer.byteLength(text);
    parts.push(untrustedData(`the attached file ${path.split(/[\\/]/).at(-1)}`, text));
  }
  return parts.length ? `\n\nThe text of the small attached files, as data:\n${parts.join("\n")}` : "";
}
