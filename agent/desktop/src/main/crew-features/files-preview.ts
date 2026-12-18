import { constants } from "node:fs";
import { open } from "node:fs/promises";
import { docxBlocks, parseDelimited, pdfText, sniffDelimiter, xlsxSheet } from "./files-docs.js";
import type { FilesPreview } from "./files-types.js";

/** Reads one file for the preview pane, choosing the viewer by extension, within per-viewer size limits. */

const MB = 1024 * 1024;
export const PREVIEW_LIMITS = { text: 2 * MB, table: 10 * MB, image: 20 * MB, document: 25 * MB } as const;
export const TOO_LARGE = "Too large to preview here. Use Open or Show in folder.";
export const NO_PREVIEW = "No preview for this kind of file. Use Open or Show in folder.";

const IMAGE_TYPES: Record<string, string> = { png: "png", jpg: "jpeg", jpeg: "jpeg", gif: "gif", webp: "webp", bmp: "bmp", ico: "x-icon" };
const CODE: Record<string, string> = {
  ts: "TypeScript", tsx: "TypeScript", js: "JavaScript", jsx: "JavaScript", mjs: "JavaScript", cjs: "JavaScript", py: "Python", rb: "Ruby",
  go: "Go", rs: "Rust", java: "Java", kt: "Kotlin", swift: "Swift", c: "C", h: "C", cpp: "C++", cc: "C++", hpp: "C++", cs: "C#", php: "PHP",
  sh: "Shell", bash: "Shell", zsh: "Shell", ps1: "PowerShell", sql: "SQL", css: "CSS", scss: "SCSS", json: "JSON", jsonl: "JSON",
  yaml: "YAML", yml: "YAML", toml: "TOML", xml: "XML", svg: "SVG", ini: "INI", lua: "Lua", r: "R", dart: "Dart", vue: "Vue", svelte: "Svelte",
};
const TEXT = new Set(["txt", "log", "text", "env.example", "gitignore", "conf", "cfg", ""]);

/** The viewer a file opens in, by its extension. */
export function viewerFor(path: string): "image" | "markdown" | "html" | "code" | "text" | "table" | "pdf" | "docx" | "xlsx" | "unknown" {
  const name = path.split("/").at(-1)!.toLowerCase();
  const extension = name.includes(".") ? name.slice(name.lastIndexOf(".") + 1) : "";
  if (extension in IMAGE_TYPES) return "image";
  if (extension === "md" || extension === "markdown" || extension === "mdx") return "markdown";
  if (extension === "html" || extension === "htm") return "html";
  if (extension === "csv" || extension === "tsv") return "table";
  if (extension === "pdf") return "pdf";
  if (extension === "docx") return "docx";
  if (extension === "xlsx") return "xlsx";
  if (extension in CODE || name === "dockerfile" || name === "makefile") return "code";
  if (TEXT.has(extension)) return "text";
  return "unknown";
}

async function readCapped(path: string, limit: number): Promise<{ bytes: Buffer; size: number } | null> {
  const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const info = await file.stat();
    if (!info.isFile()) throw new Error("Choose a regular file.");
    if (info.size > limit) return null;
    const bytes = Buffer.alloc(info.size);
    let read = 0;
    while (read < info.size) {
      const { bytesRead } = await file.read(bytes, read, info.size - read, read);
      if (!bytesRead) break;
      read += bytesRead;
    }
    return { bytes: bytes.subarray(0, read), size: info.size };
  } finally { await file.close(); }
}

async function sizeOf(path: string): Promise<number> {
  const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try { return (await file.stat()).size; } finally { await file.close(); }
}

/** Plain text, or null when the bytes are binary. */
function utf8(bytes: Buffer): string | null {
  if (bytes.subarray(0, 8192).includes(0)) return null;
  return bytes.toString("utf8");
}

/** A preview of the file at `absolute`, shown as `path`. */
export async function previewFile(absolute: string, path: string, sheet = 0): Promise<FilesPreview> {
  const viewer = viewerFor(path);
  const limit = viewer === "image" ? PREVIEW_LIMITS.image : viewer === "table" ? PREVIEW_LIMITS.table
    : viewer === "pdf" || viewer === "docx" || viewer === "xlsx" ? PREVIEW_LIMITS.document : PREVIEW_LIMITS.text;
  const read = await readCapped(absolute, limit);
  if (!read) return { kind: "none", path, size: await sizeOf(absolute), reason: TOO_LARGE };
  const { bytes, size } = read;
  const extension = path.includes(".") ? path.slice(path.lastIndexOf(".") + 1).toLowerCase() : "";
  try {
    switch (viewer) {
      case "image": return { kind: "image", path, size, dataUrl: `data:image/${IMAGE_TYPES[extension]};base64,${bytes.toString("base64")}` };
      case "pdf": return { kind: "pdf", path, size, ...pdfText(bytes) };
      case "docx": return { kind: "docx", path, size, blocks: docxBlocks(bytes) };
      case "xlsx": { const read = xlsxSheet(bytes, sheet); return { kind: "table", path, size, table: read.table, sheet: read.sheet, sheets: read.sheets, sheetIndex: read.index }; }
      case "table": {
        const text = utf8(bytes);
        if (text === null) return { kind: "none", path, size, reason: NO_PREVIEW };
        return { kind: "table", path, size, table: parseDelimited(text, extension === "tsv" ? "\t" : sniffDelimiter(text)) };
      }
      case "markdown": case "html": case "code": case "text": case "unknown": {
        const text = utf8(bytes);
        if (text === null) return { kind: "none", path, size, reason: NO_PREVIEW };
        const kind = viewer === "unknown" ? "text" : viewer;
        return { kind, path, size, text, language: kind === "code" ? CODE[extension] ?? extension.toUpperCase() : kind === "html" ? "HTML" : kind === "markdown" ? "Markdown" : "Text" };
      }
    }
  } catch (error) {
    return { kind: "none", path, size, reason: (error as Error).message };
  }
}
