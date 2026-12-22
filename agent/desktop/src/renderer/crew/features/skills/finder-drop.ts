/**
 * Reads files dropped from the system file manager into `{ path, text }` for the skills host.
 * Folders are walked (8 levels, 400 files, dotfiles and caches skipped); a file that is not UTF-8
 * text is sent with `text: null` so the host can name it as left out.
 */

export interface DroppedFile { path: string; text: string | null; base64?: string }

const MAX_FILES = 400;
const MAX_DEPTH = 8;
const MAX_BYTES = 2 * 1024 * 1024;
const SKIP = new Set(["node_modules", "__pycache__", ".git"]);

const ARCHIVE = /\.(?:zip|skill)$/i;
/** An archive goes to the host as base64 (read there in memory, never extracted); anything else as UTF-8 text or null. */
async function contentOf(file: File, path: string): Promise<DroppedFile> {
  if (ARCHIVE.test(path) && file.size <= 16 * 1024 * 1024) {
    const bytes = new Uint8Array(await file.arrayBuffer());
    let binary = "";
    for (let index = 0; index < bytes.length; index += 0x8000) binary += String.fromCharCode(...bytes.subarray(index, index + 0x8000));
    return { path, text: null, base64: btoa(binary) };
  }
  return { path, text: await textOf(file) };
}

async function textOf(file: File): Promise<string | null> {
  if (file.size > MAX_BYTES) return null;
  const bytes = new Uint8Array(await file.arrayBuffer());
  if (bytes.includes(0)) return null;
  try { return new TextDecoder("utf-8", { fatal: true }).decode(bytes); } catch { return null; }
}

const fileOf = (entry: FileSystemFileEntry) => new Promise<File>((resolve, reject) => entry.file(resolve, reject));
async function children(entry: FileSystemDirectoryEntry): Promise<FileSystemEntry[]> {
  const reader = entry.createReader();
  const all: FileSystemEntry[] = [];
  for (;;) {
    const batch = await new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject));
    if (!batch.length) return all;
    all.push(...batch);
  }
}

const PLUGIN_DIR = /^\.[a-z-]*plugin$/i;

export async function readDrop(transfer: DataTransfer): Promise<DroppedFile[]> {
  const out: DroppedFile[] = [];
  async function walk(entry: FileSystemEntry, prefix: string, depth: number): Promise<void> {
    // Dot entries are skipped, except a plugin's manifest folder (`.claude-plugin`), so a dropped plugin folder imports as a plugin.
    if (out.length >= MAX_FILES || (entry.name.startsWith(".") && !(entry.isDirectory && PLUGIN_DIR.test(entry.name))) || SKIP.has(entry.name)) return;
    const path = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (entry.isFile) out.push(await contentOf(await fileOf(entry as FileSystemFileEntry), path));
    else if (entry.isDirectory && depth < MAX_DEPTH) for (const child of await children(entry as FileSystemDirectoryEntry)) await walk(child, path, depth + 1);
  }
  const entries = [...transfer.items].map((item) => item.webkitGetAsEntry?.()).filter((entry): entry is FileSystemEntry => !!entry);
  if (entries.length) for (const entry of entries) await walk(entry, "", 0);
  else for (const file of [...transfer.files]) out.push(await contentOf(file, file.name));
  return out;
}

export const hasFiles = (transfer: DataTransfer | null) => !!transfer && [...transfer.types].includes("Files");
