/**
 * Where the media tools read inputs and write what they produce.
 *
 * The CLI reads and writes as the user who runs it. The headless runner is root, so it plugs in
 * operations that act as the sandbox account (runner/sandbox.ts), like every other file tool, and
 * the files the agent makes belong to the account that runs its commands.
 */

import { access, mkdir, readFile, writeFile } from "node:fs/promises";
import { basename, dirname, extname, isAbsolute, join, normalize, relative } from "node:path";

/** Byte-level file operations on absolute paths. */
export interface MediaFileOperations {
  readFile(path: string): Promise<Uint8Array>;
  writeFile(path: string, bytes: Uint8Array): Promise<void>;
  exists(path: string): Promise<boolean>;
}

/** The current user's own file operations. */
export const localMediaFileOperations: MediaFileOperations = {
  readFile: async (path) => new Uint8Array(await readFile(path)),
  writeFile: async (path, bytes) => {
    await mkdir(dirname(path), { recursive: true });
    await writeFile(path, bytes);
  },
  exists: async (path) => {
    try {
      await access(path);
      return true;
    } catch {
      return false;
    }
  }
};

/** The folder the tools save into, relative to the working directory. */
export const MEDIA_OUTPUT_DIR = "generated";

/** What a file's leading bytes are, among the types the tools produce or read. */
export function sniffMime(bytes: Uint8Array): { mime: string; ext: string } | null {
  const at = (index: number) => bytes[index] ?? -1;
  const ascii = (start: number, text: string) => [...text].every((char, index) => at(start + index) === char.charCodeAt(0));
  if (at(0) === 0x89 && ascii(1, "PNG")) return { mime: "image/png", ext: "png" };
  if (at(0) === 0xff && at(1) === 0xd8 && at(2) === 0xff) return { mime: "image/jpeg", ext: "jpg" };
  if (ascii(0, "GIF87a") || ascii(0, "GIF89a")) return { mime: "image/gif", ext: "gif" };
  if (ascii(0, "RIFF") && ascii(8, "WEBP")) return { mime: "image/webp", ext: "webp" };
  if (ascii(0, "RIFF") && ascii(8, "WAVE")) return { mime: "audio/wav", ext: "wav" };
  if (ascii(0, "OggS")) return { mime: "audio/ogg", ext: "ogg" };
  if (ascii(0, "fLaC")) return { mime: "audio/flac", ext: "flac" };
  if (ascii(0, "ID3")) return { mime: "audio/mpeg", ext: "mp3" };
  if (at(0) === 0xff && (at(1) & 0xe0) === 0xe0) return (at(1) & 0x06) === 0 ? { mime: "audio/aac", ext: "aac" } : { mime: "audio/mpeg", ext: "mp3" };
  if (ascii(4, "ftyp")) return ascii(8, "M4A ") ? { mime: "audio/mp4", ext: "m4a" } : { mime: "video/mp4", ext: "mp4" };
  if (at(0) === 0x1a && at(1) === 0x45 && at(2) === 0xdf && at(3) === 0xa3) return { mime: "video/webm", ext: "webm" };
  return null;
}

/** A short file name from a prompt: `a red fox in snow!` -> `red-fox-in-snow`. */
export function slugFromPrompt(prompt: string, fallback: string): string {
  const words = prompt
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[^a-z0-9\s-]/g, " ")
    .split(/[\s-]+/)
    .filter((word) => word !== "" && !["a", "an", "the", "of", "please", "me", "draw", "make", "generate", "create"].includes(word));
  let slug = words.slice(0, 6).join("-").slice(0, 48);
  while (slug.endsWith("-")) slug = slug.slice(0, -1);
  return slug === "" ? fallback : slug;
}

/**
 * The working-directory-relative path of an input the agent named, or undefined when it lies
 * outside the working directory.
 */
export function workspacePath(cwd: string, path: string): { absolute: string; relative: string } | undefined {
  const absolute = normalize(isAbsolute(path) ? path : join(cwd, path));
  const inside = relative(cwd, absolute);
  if (inside === "" || inside.startsWith("..") || isAbsolute(inside)) return undefined;
  return { absolute, relative: inside };
}

/**
 * Save produced bytes as `generated/<stem>.<ext>` (or `<stem>-2`, `-3`, ... when taken), and
 * return the working-directory-relative path.
 */
export async function saveOutput(files: MediaFileOperations, cwd: string, stem: string, ext: string, bytes: Uint8Array): Promise<string> {
  for (let attempt = 1; attempt < 1000; attempt += 1) {
    const name = `${MEDIA_OUTPUT_DIR}/${stem}${attempt === 1 ? "" : `-${attempt}`}.${ext}`;
    const absolute = join(cwd, name);
    if (await files.exists(absolute)) continue;
    await files.writeFile(absolute, bytes);
    return name;
  }
  throw new Error(`Could not find a free file name for ${stem}.${ext} in ${MEDIA_OUTPUT_DIR}/.`);
}

/** A file's name without its folder or extension: `uploads/memo.mp3` -> `memo`. */
export function fileStem(path: string): string {
  const name = basename(path);
  return name.slice(0, name.length - extname(name).length);
}
