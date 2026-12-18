import { realpath } from "node:fs/promises";
import { tmpdir } from "node:os";
import { sep } from "node:path";
import type { FilesFolderInfo } from "./files-types.js";
import type { CrewFeatureContext } from "./types.js";

/**
 * Working folders (which folder a bot or channel works in, and the folders chosen recently) and
 * which files a chat's replies named, for the Library's "Not shared".
 */

const MAX_RECENT = 6;
const SHARED_TEXT = 2 * 1024 * 1024;
type Chat = { kind: "bot" | "channel"; id: string };
export type FolderChoice = { kind: "private" } | { kind: "project"; path: string };

export function chatRecord(ctx: CrewFeatureContext, chat: unknown) {
  const value = chat as Partial<Chat> | null;
  const roster = ctx.roster();
  const record = value?.kind === "bot" ? roster.bots.find((bot) => bot.id === value.id)
    : value?.kind === "channel" ? roster.channels.find((channel) => channel.id === value.id) : undefined;
  if (!record || typeof value?.id !== "string") throw new Error("Choose a bot or a channel.");
  return { chat: { kind: value.kind!, id: value.id }, record };
}

export function folderChoice(value: unknown): FolderChoice {
  const folder = value as Partial<{ kind: string; path: unknown }> | null;
  if (folder?.kind === "private") return { kind: "private" };
  if (folder?.kind === "project" && typeof folder.path === "string" && folder.path.length <= 4096) return { kind: "project", path: folder.path };
  throw new Error("Choose a folder.");
}

/** A private folder lives in the app's temporary area (`<tmp>/exp-code-<profile>/`); any other folder is one of the user's. */
export async function folderInfo(ctx: CrewFeatureContext, chat: unknown): Promise<FilesFolderInfo> {
  const { record } = chatRecord(ctx, chat);
  const path = await ctx.app.workingDirectory(record.conversationId);
  const temporary = await realpath(tmpdir()).catch(() => tmpdir());
  const real = await realpath(path).catch(() => path);
  const privateFolder = "leadId" in record ? record.folder.kind === "private" : real.startsWith(`${temporary}${sep}exp-code-`);
  const { recent } = await ctx.readJson<{ recent: string[] }>("folders.json", { recent: [] });
  return { kind: privateFolder ? "private" : "project", path: real, recent: recent.filter((entry) => entry !== real) };
}

export async function rememberFolder(ctx: CrewFeatureContext, path: string): Promise<void> {
  const { recent } = await ctx.readJson<{ recent: string[] }>("folders.json", { recent: [] });
  await ctx.writeJson("folders.json", { recent: [path, ...recent.filter((entry) => entry !== path)].slice(0, MAX_RECENT) });
}

/** Everything the bots wrote in a conversation's replies, bounded. */
export async function replyText(ctx: CrewFeatureContext, conversationId: string): Promise<string> {
  if (!ctx.app.history) return "";
  let text = "";
  for (const turn of await ctx.app.history(conversationId).catch(() => [])) {
    for (const event of turn.events) if (event.type === "text") text += event.delta;
    if (text.length > SHARED_TEXT) break;
  }
  return text;
}

/** Whether replies named a file: its path, or its name when the name is distinctive (has an extension). */
export function namedIn(text: string, path: string): boolean {
  if (!text) return false;
  if (text.includes(path)) return true;
  const name = path.split("/").at(-1)!;
  if (!/\.[A-Za-z0-9]+$/.test(name) || name.length < 4) return false;
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return new RegExp(`(^|[\\s\`'"(\\[/])${escaped}($|[\\s\`'").,:;!?\\]])`).test(text);
}
