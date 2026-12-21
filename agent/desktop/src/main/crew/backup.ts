import { constants } from "node:fs";
import { lstat, mkdir, open, readdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { dirname, isAbsolute, join } from "node:path";
import type { Conversation, CrewRoster } from "../../shared.js";
import { migrateRoster } from "../crew-roster.js";
import { checkedId, readBytes, writeJson } from "../storage.js";
import { archivePath, BACKUP_MAX_BYTES, openBackup, readZip, sealBackup, writeZip, type ArchiveEntry } from "./backup-archive.js";
import { CONTROL_FILE } from "./control.js";
import { TOKENS_FILE } from "./pairing.js";

/**
 * A whole-profile backup of Crew: the roster, every bot's and channel's conversation (its run
 * history, transcript and skills), the files in their private folders, feature data under
 * `crew/`, and the app's own skills. Never the sign-in, connector accounts or their approvals,
 * nor the files of project folders a channel works in (they stay where they are).
 */
export const BACKUP_FORMAT = "exp-code-crew-backup";
export const BACKUP_VERSION = 1;
export const BACKUP_EXTENSION = "crewbackup";
/** What a backup never holds, as the export dialog lists it. */
export const BACKUP_EXCLUDES = ["Your sign-in", "Connected apps, their accounts and approvals", "Files in project folders"] as const;

/** `<app data>/`: where `crew/`, `conversations/` and `skills/` live. */
export interface ProfilePaths { root: string; crew: string; conversations: string; skills: string; restore: string }
export const profilePaths = (root: string): ProfilePaths => ({
  root, crew: join(root, "crew"), conversations: join(root, "conversations"), skills: join(root, "skills"), restore: join(root, "crew-restore"),
});
/** A feature's data folder is `<app data>/crew/<id>`, so the profile is two levels up. */
export const profileOf = (featureDataDir: string): ProfilePaths => profilePaths(dirname(dirname(featureDataDir)));

/** One conversation as `conversations/index.json` keeps it, without its connector choices. */
export type BackupConversation = Pick<Conversation, "id" | "title" | "workspace" | "updatedAt" | "runs" | "archived" | "temporary">;

export interface BackupManifest {
  format: typeof BACKUP_FORMAT;
  version: number;
  createdAt: number;
  appVersion: string;
  conversations: BackupConversation[];
  bots: string[];
  channels: string[];
}

/** What a backup holds, for the dialogs. */
export interface BackupSummary { createdAt: number; appVersion: string; bots: string[]; channels: string[]; conversations: number; files: number; bytes: number }

/** Files and folders under `crew/` that belong to this one running app, not the profile. */
const RUNNING_FILES = new Set([CONTROL_FILE, TOKENS_FILE]);
const skippedCrew = (name: string, depth: number) => (depth === 0 && name === "backup") || RUNNING_FILES.has(name);
const skippedFile = (name: string) => name.endsWith(".tmp") || name.endsWith(".sock") || name === ".DS_Store";

/** Every regular file under `folder`, as archive entries under `prefix`. Links and devices are left out. */
async function walk(folder: string, prefix: string, out: ArchiveEntry[], budget: { bytes: number }, skip?: (name: string, depth: number) => boolean, depth = 0): Promise<void> {
  const entries = await readdir(folder, { withFileTypes: true }).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return [];
    throw error;
  });
  for (const entry of entries.sort((a, b) => a.name.localeCompare(b.name))) {
    if (skip?.(entry.name, depth) || skippedFile(entry.name)) continue;
    const path = join(folder, entry.name);
    const name = `${prefix}/${entry.name}`;
    if (entry.isDirectory()) await walk(path, name, out, budget, skip, depth + 1);
    else if (entry.isFile()) {
      const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
      try {
        const info = await file.stat();
        if (!info.isFile()) continue;
        if ((budget.bytes += info.size) > BACKUP_MAX_BYTES) throw new Error("This profile is larger than one backup can hold (1.5 GB). Remove large files from your bots' folders first.");
        out.push({ path: archivePath(name), data: await readBytes(file, info.size), mode: info.mode & 0o777 });
      } finally { await file.close(); }
    }
  }
}

/** The raw index rows of these conversations, as the app saved them. */
async function indexRows(paths: ProfilePaths): Promise<Conversation[]> {
  try {
    const rows: unknown = JSON.parse(await readFile(join(paths.conversations, "index.json"), "utf8"));
    if (!Array.isArray(rows)) throw new Error("The conversation list is damaged.");
    return rows as Conversation[];
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return [];
    throw error;
  }
}

const conversationIds = (roster: CrewRoster) => [...roster.bots.map((bot) => bot.conversationId), ...roster.channels.map((channel) => channel.conversationId)];

/**
 * Reads the whole profile into archive entries. `workspace(id)` is where a private (temporary)
 * conversation keeps its files.
 */
export async function collectBackup(paths: ProfilePaths, roster: CrewRoster, appVersion: string, workspace: (conversationId: string) => string): Promise<{ entries: ArchiveEntry[]; manifest: BackupManifest }> {
  const wanted = new Set(conversationIds(roster));
  const rows = (await indexRows(paths)).filter((row) => wanted.has(row.id));
  const conversations: BackupConversation[] = rows.map((row) => ({ id: row.id, title: row.title, workspace: row.workspace, updatedAt: row.updatedAt, runs: row.runs,
    ...(row.archived ? { archived: true } : {}), ...(row.temporary ? { temporary: true as const } : {}) }));
  const entries: ArchiveEntry[] = [];
  const budget = { bytes: 0 };
  await walk(paths.crew, "crew", entries, budget, skippedCrew);
  await walk(paths.skills, "skills", entries, budget, (name, depth) => depth > 0 || !name.endsWith(".md"));
  for (const row of conversations) {
    await walk(join(paths.conversations, checkedId(row.id)), `conversations/${row.id}`, entries, budget);
    if (row.temporary) await walk(workspace(row.id), `workspaces/${row.id}`, entries, budget);
  }
  const manifest: BackupManifest = { format: BACKUP_FORMAT, version: BACKUP_VERSION, createdAt: Date.now(), appVersion, conversations,
    bots: roster.bots.map((bot) => bot.name), channels: roster.channels.map((channel) => channel.name) };
  return { entries, manifest };
}

/** Writes a backup file of the profile. */
export async function writeBackup(path: string, collected: { entries: ArchiveEntry[]; manifest: BackupManifest }, password: string | null): Promise<BackupSummary> {
  const manifestEntry = { path: "manifest.json", data: Buffer.from(JSON.stringify(collected.manifest, null, 2)) };
  const zip = writeZip([manifestEntry, ...collected.entries]);
  const sealed = await sealBackup(zip, password);
  const temporary = `${path}.partial`;
  await writeFile(temporary, sealed, { mode: 0o600 });
  await rename(temporary, path);
  return summarize(collected.manifest, collected.entries);
}

export function summarize(manifest: BackupManifest, entries: readonly ArchiveEntry[]): BackupSummary {
  return { createdAt: manifest.createdAt, appVersion: manifest.appVersion, bots: manifest.bots, channels: manifest.channels, conversations: manifest.conversations.length,
    files: entries.filter((entry) => entry.path.startsWith("workspaces/")).length, bytes: entries.reduce((sum, entry) => sum + entry.data.length, 0) };
}

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const invalid = (why: string) => new Error(`This backup cannot be restored: ${why}`);

function checkedConversation(value: unknown): BackupConversation {
  if (!isRecord(value)) throw invalid("a conversation is damaged.");
  const { id, title, workspace, updatedAt, runs, archived, temporary } = value;
  try { checkedId(id); (Array.isArray(runs) ? runs : [null]).forEach(checkedId); } catch { throw invalid("a conversation has a damaged id."); }
  if (typeof title !== "string" || !title.trim() || title.length > 200 || typeof workspace !== "string" || !isAbsolute(workspace) || workspace.length > 4096
    || typeof updatedAt !== "number" || !Number.isFinite(updatedAt) || (archived !== undefined && typeof archived !== "boolean") || (temporary !== undefined && temporary !== true)) {
    throw invalid("a conversation is damaged.");
  }
  return { id: id as string, title, workspace, updatedAt, runs: runs as string[], ...(archived ? { archived: true } : {}), ...(temporary ? { temporary: true as const } : {}) };
}

/** A backup read and checked in full; nothing on disk has changed. */
export interface CheckedBackup { manifest: BackupManifest; roster: CrewRoster; entries: ArchiveEntry[] }

/**
 * Opens and checks every part of a backup: the password, every file's checksum and name, the
 * manifest, the roster, and that each conversation the roster names is in it with nothing extra.
 */
export async function checkBackup(file: Buffer, password: string | null): Promise<CheckedBackup> {
  const entries = readZip(await openBackup(file, password));
  const manifestEntry = entries.find((entry) => entry.path === "manifest.json");
  if (!manifestEntry) throw invalid("it has no manifest.");
  let raw: unknown;
  try { raw = JSON.parse(manifestEntry.data.toString("utf8")); } catch { throw invalid("its manifest is damaged."); }
  if (!isRecord(raw) || raw.format !== BACKUP_FORMAT) throw invalid("it is not a Crew backup.");
  if (typeof raw.version !== "number" || raw.version > BACKUP_VERSION) throw new Error("This backup was made by a newer version of Exp Desktop. Update the app to restore it.");
  if (raw.version !== BACKUP_VERSION || !Array.isArray(raw.conversations) || typeof raw.createdAt !== "number" || typeof raw.appVersion !== "string") throw invalid("its manifest is damaged.");
  const conversations = raw.conversations.map(checkedConversation);
  const ids = new Set(conversations.map((row) => row.id));
  if (ids.size !== conversations.length) throw invalid("a conversation appears twice.");
  const rosterEntry = entries.find((entry) => entry.path === "crew/roster.json");
  let roster: CrewRoster = { bots: [], channels: [] };
  if (rosterEntry) {
    try { roster = migrateRoster(JSON.parse(rosterEntry.data.toString("utf8"))); }
    catch (error) { throw invalid((error as Error).message.replace(/^The Crew roster/, "its roster")); }
  }
  const named = conversationIds(roster);
  if (named.some((id) => !ids.has(id)) || named.length !== ids.size) throw invalid("its roster and conversations do not match.");
  const temporary = new Set(conversations.filter((row) => row.temporary).map((row) => row.id));
  for (const { path } of entries) {
    const [top, id, rest] = path.split("/", 3);
    const ok = path === "manifest.json" || (top === "crew" && id !== undefined && !path.split("/").slice(1).some((part, depth) => skippedCrew(part, depth)))
      || (top === "skills" && id !== undefined && rest === undefined && /^[a-z0-9]+(?:-[a-z0-9]+)*\.md$/.test(id))
      || (top === "conversations" && id !== undefined && ids.has(id) && rest !== undefined)
      || (top === "workspaces" && id !== undefined && temporary.has(id) && rest !== undefined);
    if (!ok) throw invalid(`it holds an unexpected file (${path.slice(0, 120)}).`);
  }
  const manifest: BackupManifest = { format: BACKUP_FORMAT, version: BACKUP_VERSION, createdAt: raw.createdAt, appVersion: raw.appVersion, conversations,
    bots: roster.bots.map((bot) => bot.name), channels: roster.channels.map((channel) => channel.name) };
  return { manifest, roster, entries: entries.filter((entry) => entry !== manifestEntry) };
}

/** The marker a staged restore leaves for the next start; written last, so a half-staged one is ignored. */
export const READY_FILE = "ready.json";
export interface StagedRestore { manifest: BackupManifest; stagedAt: number }

/** Writes a checked backup beside the profile, for the next start to swap in. */
export async function stageRestore(paths: ProfilePaths, checked: CheckedBackup): Promise<void> {
  const staged = join(paths.restore, "staged");
  await rm(staged, { recursive: true, force: true });
  await mkdir(staged, { recursive: true, mode: 0o700 });
  for (const entry of checked.entries) {
    const path = join(staged, ...entry.path.split("/"));
    await mkdir(dirname(path), { recursive: true, mode: 0o700 });
    await writeFile(path, entry.data, { mode: (entry.mode ?? 0o600) & 0o700 || 0o600, flag: "wx" });
  }
  const ready: StagedRestore = { manifest: checked.manifest, stagedAt: Date.now() };
  await writeJson(join(staged, READY_FILE), ready);
}

/** A restore that waits for the next start, if one does. */
export async function pendingRestore(paths: ProfilePaths): Promise<StagedRestore | null> {
  try { return JSON.parse(await readFile(join(paths.restore, "staged", READY_FILE), "utf8")) as StagedRestore; }
  catch { return null; }
}

/** Drops a staged restore before the next start uses it. */
export async function cancelRestore(paths: ProfilePaths): Promise<void> {
  await rm(join(paths.restore, "staged"), { recursive: true, force: true });
}

/** Whether a path names a regular file (not a link) the dialogs may read. */
export async function readBackupFile(path: string): Promise<Buffer> {
  const info = await lstat(path);
  if (!info.isFile()) throw new Error("Choose a backup file.");
  if (info.size > BACKUP_MAX_BYTES * 1.1) throw new Error("This file is too large to be a Crew backup.");
  const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try { return await readBytes(file, info.size); } finally { await file.close(); }
}
