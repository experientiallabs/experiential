import type { readZip } from "../../crew-features/files-docs.js";
import { scrubBundle } from "../setup-file.js";
import { emptyBundle, type SetupBundle } from "../types.js";

/**
 * Account data exports from chat assistants, as `.zip` files the person downloaded. Only the files
 * that hold what an assistant remembers are opened (saved memory, project instructions); chat
 * histories (`conversations*.json`) are never read. Neither vendor documents these files' shapes, so
 * every field is optional and anything unexpected is skipped.
 *
 * - Claude (claude.ai): `memories.json` (account memory, per-project memory) and `projects.json`
 *   (each project's custom instructions). Each project becomes a bot (Crew); the account memory
 *   becomes what every bot knows about the person.
 * - ChatGPT: its export holds chat history, not saved memories; a memory file, if one is ever
 *   present, is read the same way, otherwise the review says to use Ask your AI instead.
 */
export const ACCOUNT_EXPORT_MAX_BYTES = 1024 * 1024 * 1024;
const TEXT_MAX = 64_000;
const MAX_PROJECTS = 64;

type Zip = ReturnType<typeof readZip>;
const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const text = (value: unknown, max = TEXT_MAX) => typeof value === "string" ? value.trim().slice(0, max) : "";
const top = (name: string) => name.split("/").at(-1)!.toLowerCase();

function json(zip: Zip, entry: string | undefined): unknown {
  if (!entry) return undefined;
  try {
    const data = zip.read(entry);
    return data ? JSON.parse(data.toString("utf8")) : undefined;
  } catch { return undefined; }
}

/** Every text a memory document holds, as lines: strings, or the text-like fields of records. */
function memoryLines(value: unknown, depth = 0): string[] {
  if (depth > 4) return [];
  if (typeof value === "string") return value.trim() ? [value.trim()] : [];
  if (Array.isArray(value)) return value.flatMap((entry) => memoryLines(entry, depth + 1));
  if (!isRecord(value)) return [];
  for (const key of ["content", "text", "memory", "value"]) if (typeof value[key] === "string") return memoryLines(value[key], depth + 1);
  return [];
}

export function accountExportBundle(name: string, zip: Zip): SetupBundle {
  const files = new Map(zip.names.filter((entry) => !entry.endsWith("/")).map((entry) => [top(entry), entry]));
  const memories = json(zip, files.get("memories.json"));
  const record = Array.isArray(memories) ? memories.find(isRecord) : isRecord(memories) ? memories : undefined;
  // A Claude export's memory names its two parts; ChatGPT's export (if it ever holds a memory file) does not.
  const looksLikeClaude = files.has("projects.json") || (!!record && ("conversations_memory" in record || "project_memories" in record));
  const looksLikeChatGpt = [...files.keys()].some((entry) => /^conversations(?:-\d+)?\.json$/.test(entry)) || files.has("chat.html") || files.has("message_feedback.json");
  const bundle = emptyBundle({ kind: "file", name });
  if (looksLikeClaude) {
    const account = text(record?.conversations_memory);
    if (account) bundle.person = account;
    const projectMemory = isRecord(record?.project_memories) ? record.project_memories : {};
    const projects = json(zip, files.get("projects.json"));
    const used = new Set<string>();
    for (const project of (Array.isArray(projects) ? projects : []).filter(isRecord).slice(0, MAX_PROJECTS)) {
      const title = text(project.name, 40);
      const instructions = text(project.prompt_template, 8000);
      const memory = text(projectMemory[String(project.uuid)]);
      if (!title || (!instructions && !memory) || used.has(title.toLowerCase())) continue;
      used.add(title.toLowerCase());
      bundle.bots.push({ name: title, role: text(project.description, 80).split("\n")[0]!, personality: instructions, connectors: [],
        ...(memory ? { memory: { main: memory, topics: [] } } : {}) });
    }
    if (!bundle.person && !bundle.bots.length) bundle.notes.push({ key: "setup.note.exportEmpty" });
    return scrubBundle(bundle);
  }
  if (looksLikeChatGpt) {
    const memoryFile = [...files.entries()].find(([entry]) => /memor/.test(entry) && entry.endsWith(".json"))?.[1];
    const lines = memoryLines(json(zip, memoryFile)).map((line) => line.slice(0, 2000)).slice(0, 500);
    if (lines.length) bundle.person = lines.map((line) => `- ${line}`).join("\n").slice(0, TEXT_MAX);
    else bundle.notes.push({ key: "setup.note.noMemories" });
    return scrubBundle(bundle);
  }
  throw new Error(`${name} is not an account export this app can read.`);
}
