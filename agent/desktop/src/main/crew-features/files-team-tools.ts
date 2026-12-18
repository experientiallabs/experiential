import { lstat, mkdir, readFile } from "node:fs/promises";
import { readSmallText } from "./files-history.js";
import { cleanRelative, confined, walk } from "./files-paths.js";
import { previewFile } from "./files-preview.js";
import type { FilesAction } from "./files-types.js";
import { teamFilesDir, writeTextAtomic } from "./knowledge-io.js";
import type { CrewFeatureContext, CrewTool } from "./types.js";

/**
 * The bots' tools on the team folder: list and read for every bot, write only for bots whose
 * "Can edit team files" setting is on. Paths stay inside the folder; links are refused.
 */

const READ_CHARS = 60_000;
const WRITE_BYTES = 1024 * 1024;
const LIST_LINES = 400;

const PATH_SCHEMA = { type: "string", description: "A path relative to the team folder, like notes/plan.md." };

function size(bytes: number): string {
  return bytes < 1024 ? `${bytes} B` : bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(1)} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

/** Reads a file the way a bot needs it: text, a table as CSV, a PDF's or document's text. */
async function readForBot(absolute: string, path: string): Promise<string> {
  const preview = await previewFile(absolute, path);
  let text: string;
  switch (preview.kind) {
    case "text": case "markdown": case "code": case "html": text = preview.text; break;
    case "table": text = `${preview.sheet ? `Sheet ${preview.sheet} of ${preview.sheets?.join(", ")}\n` : ""}${preview.table.rows
      .map((row) => row.map((cell) => /[",\n]/.test(cell) ? `"${cell.replaceAll('"', '""')}"` : cell).join(",")).join("\n")}`
      + (preview.table.truncated ? `\n[${preview.table.totalRows} rows in all; the rest are not shown.]` : ""); break;
    case "pdf": text = `PDF, ${preview.pages} page${preview.pages === 1 ? "" : "s"}.\n\n${preview.text || "[No readable text.]"}`; break;
    case "docx": text = preview.blocks.map((block) => block.heading ? `${"#".repeat(block.heading)} ${block.text}` : block.text).join("\n\n"); break;
    case "image": return `${path} is an image (${size(preview.size)}).`;
    case "none": return `${path} (${size(preview.size)}): ${preview.reason}`;
  }
  return text.length > READ_CHARS ? `${text.slice(0, READ_CHARS)}\n[Truncated: the file is longer.]` : text;
}

export function teamTools(ctx: CrewFeatureContext, canEdit: boolean, wrote: (path: string, action: FilesAction, before: string | null) => Promise<void>): CrewTool[] {
  const dir = async () => { const path = teamFilesDir(ctx); await mkdir(path, { recursive: true, mode: 0o700 }); return path; };
  const tools: CrewTool[] = [{
    name: "team_files_list",
    description: "List the team folder shared by everyone on the team: each file's path, size and last change, newest first.",
    parameters: { type: "object", properties: { folder: { ...PATH_SCHEMA, description: "A subfolder to list; leave out for the whole folder." } }, additionalProperties: false },
    readOnly: true,
    approval: "never",
    run: async (args) => {
      const folder = cleanRelative(args.folder ?? "", "Folder");
      const base = await confined(await dir(), folder);
      const info = await lstat(base).catch(() => null);
      if (!info) return folder ? `There is no folder ${folder} in the team files.` : "The team folder is empty.";
      if (!info.isDirectory()) throw new Error(`${folder} is a file. Read it with team_files_read.`);
      const listing = await walk(base);
      if (!listing.files.length) return folder ? `${folder} is empty.` : "The team folder is empty.";
      const prefix = folder ? `${folder}/` : "";
      const lines = listing.files.slice(0, LIST_LINES).map((file) => `${prefix}${file.path}  ${size(file.size)}  ${new Date(file.modified).toISOString().slice(0, 16).replace("T", " ")}`);
      if (listing.files.length > LIST_LINES || listing.truncated) lines.push("[More files are not listed.]");
      return lines.join("\n");
    },
  }, {
    name: "team_files_read",
    description: "Read a file of the team folder. Text and code come back as they are; tables as CSV; PDFs, Word documents and spreadsheets as their text.",
    parameters: { type: "object", properties: { path: PATH_SCHEMA }, required: ["path"], additionalProperties: false },
    readOnly: true,
    approval: "never",
    run: async (args) => {
      const path = cleanRelative(args.path);
      if (!path) throw new Error("Name a file to read.");
      const absolute = await confined(await dir(), path);
      const info = await lstat(absolute).catch(() => null);
      if (!info?.isFile()) throw new Error(`There is no file ${path} in the team files.`);
      return readForBot(absolute, path);
    },
  }];
  if (canEdit) tools.push({
    name: "team_files_write",
    description: "Create or change a text file in the team folder shared by everyone on the team. Files in templates/ are read-only.",
    parameters: {
      type: "object",
      properties: {
        path: PATH_SCHEMA,
        content: { type: "string", description: "The text to write." },
        mode: { type: "string", enum: ["create", "replace", "append"], description: "create (fails if the file exists), replace, or append. Default replace." },
      },
      required: ["path", "content"],
      additionalProperties: false,
    },
    readOnly: false,
    approval: "never",
    run: async (args) => {
      const path = cleanRelative(args.path);
      if (!path) throw new Error("Name a file to write.");
      if (path === "templates" || path.startsWith("templates/")) throw new Error("Files in templates/ are read-only.");
      if (typeof args.content !== "string") throw new Error("Give the text to write.");
      const mode = args.mode ?? "replace";
      if (mode !== "create" && mode !== "replace" && mode !== "append") throw new Error("mode is create, replace or append.");
      const absolute = await confined(await dir(), path);
      const info = await lstat(absolute).catch(() => null);
      if (info && !info.isFile()) throw new Error(`${path} is a folder.`);
      if (info && mode === "create") throw new Error(`${path} already exists. Use mode replace or append.`);
      const before = info ? await readSmallText(absolute) : null;
      const text = mode === "append" && info ? `${await readFile(absolute, "utf8")}${args.content}` : args.content;
      if (Buffer.byteLength(text) > WRITE_BYTES) throw new Error("Team files written by a bot are limited to 1 MB.");
      await writeTextAtomic(absolute, text);
      await wrote(path, info ? "changed" : "created", before);
      return `${info ? "Updated" : "Created"} ${path} in the team files.`;
    },
  });
  return tools;
}
