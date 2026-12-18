/**
 * Reads files dropped from the system file manager into `{ path, text }` for the skills host.
 * Folders are walked (8 levels, 400 files, dotfiles and caches skipped); a file that is not UTF-8
 * text is sent with `text: null` so the host can name it as left out.
 */

export interface DroppedFile { path: string; text: string | null }
export const SKILL_DRAG = "application/x-crew-skills";

const MAX_FILES = 400;
const MAX_DEPTH = 8;
const MAX_BYTES = 2 * 1024 * 1024;
const SKIP = new Set(["node_modules", "__pycache__", ".git"]);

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

export async function readDrop(transfer: DataTransfer): Promise<DroppedFile[]> {
  const out: DroppedFile[] = [];
  async function walk(entry: FileSystemEntry, prefix: string, depth: number): Promise<void> {
    if (out.length >= MAX_FILES || entry.name.startsWith(".") || SKIP.has(entry.name)) return;
    const path = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (entry.isFile) out.push({ path, text: await textOf(await fileOf(entry as FileSystemFileEntry)) });
    else if (entry.isDirectory && depth < MAX_DEPTH) for (const child of await children(entry as FileSystemDirectoryEntry)) await walk(child, path, depth + 1);
  }
  const entries = [...transfer.items].map((item) => item.webkitGetAsEntry?.()).filter((entry): entry is FileSystemEntry => !!entry);
  if (entries.length) for (const entry of entries) await walk(entry, "", 0);
  else for (const file of [...transfer.files]) out.push({ path: file.name, text: await textOf(file) });
  return out;
}

export const hasFiles = (transfer: DataTransfer | null) => !!transfer && [...transfer.types].includes("Files");
export const hasSkills = (transfer: DataTransfer | null) => !!transfer && [...transfer.types].includes(SKILL_DRAG);
