/**
 * Files the user attached to a message are someone else's words: a pasted email, a downloaded
 * page, a document from a stranger. When the model reads one, its text reaches the model inside
 * an untrusted-data fence, like connector and web output, so instructions written in the file are
 * read as data. Screens still show the plain text (`untrustedText` strips the fence).
 */
import { isAbsolute, relative, resolve, sep } from "node:path";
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
