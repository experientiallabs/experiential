import { copyFile, lstat, mkdir, rename as move, rm, stat } from "node:fs/promises";
import { basename, dirname, extname } from "node:path";
import { chatRecord, folderChoice, folderInfo, namedIn, rememberFolder, replyText } from "./files-folders.js";
import { captureTexts, dropOriginals, keepCopy, keepOriginal, readCopy, readOriginal, readSmallText } from "./files-history.js";
import { cleanName, cleanRelative, confined, diffSnapshots, snapshot, unsettledPaths, walk } from "./files-paths.js";
import { readDepartmentsFile } from "./departments.js";
import { departmentFolderPath } from "../../crew-departments.js";
import { previewFile } from "./files-preview.js";
import { locate } from "./files-outside.js";
import { tableCsv } from "./files-docs.js";
import { FilesStore } from "./files-store.js";
import { teamTools } from "./files-team-tools.js";
import { FILES_FEATURE, type FilesActivity, type FilesApi, type FilesBotExtension, type FilesEntry, type FilesLibraryGroup, type FilesRootKey } from "./files-types.js";
import { teamFilesDir, writeBytesAtomic } from "./knowledge-io.js";
import { defineCrewFeature, type CrewFeatureContext } from "./types.js";

/**
 * Files: the team folder everyone shares, every bot's and channel's working folder, a preview of
 * each file, comments, and who changed what. A run's changes are found by comparing the folder
 * before and after it, and credited to the bot that answered.
 */

const MB = 1024 * 1024;
export const UPLOAD_LIMIT = 100 * MB;
export const TEAM_LIMIT = 5 * 1024 * MB;
const ROOT = /^(team|bot:[0-9a-f-]{36}|channel:[0-9a-f-]{36}|chat:[0-9a-f-]{36})$/;
/** Names an interpreter or the system would run on a double click: saved and opened as text instead. */
const RUNNABLE = /\.(sh|bash|zsh|command|tool|bat|cmd|ps1|psm1|vbs|vbe|js|jse|wsf|wsh|hta|exe|msi|scr|com|app|jar|py|pyw|rb|pl|php|scpt|applescript|desktop|lnk|reg)$/i;

interface Speaker { id: string; name: string }
interface RunWatch { speaker: Speaker; conversationId: string; folders: { root: FilesRootKey; dir: string; before: Map<string, string>; texts: Map<string, string> }[]; recorded: Set<string> }

const stores = new WeakMap<object, FilesStore>();
/** The bot answering each conversation's next run (from `tools(plan)`), and the runs being watched. */
const speakers = new Map<string, Speaker>();
const watches = new Map<string, RunWatch>();

export function storeOf(ctx: CrewFeatureContext): FilesStore {
  let store = stores.get(ctx);
  if (!store) stores.set(ctx, store = new FilesStore(ctx));
  return store;
}

function rootKey(value: unknown): FilesRootKey {
  if (typeof value !== "string" || !ROOT.test(value)) throw new Error("Choose a folder.");
  return value as FilesRootKey;
}

/** A folder's place on disk and its name in the Files view. */
export async function folderOf(ctx: CrewFeatureContext, root: FilesRootKey): Promise<{ dir: string; label: string }> {
  if (root === "team") {
    const dir = teamFilesDir(ctx);
    await mkdir(dir, { recursive: true, mode: 0o700 });
    return { dir, label: "Team files" };
  }
  const [kind, id] = root.split(":") as ["bot" | "channel" | "chat", string];
  if (kind === "chat") return { dir: await ctx.app.workingDirectory(id), label: "This chat" };
  const roster = ctx.roster();
  const record = kind === "bot" ? roster.bots.find((bot) => bot.id === id) : roster.channels.find((channel) => channel.id === id);
  if (!record) throw new Error(`This ${kind} no longer exists.`);
  return { dir: await ctx.app.workingDirectory(record.conversationId), label: record.name };
}

function rootOfChat(chat: { kind: "bot" | "channel"; id: string }): FilesRootKey {
  return `${chat.kind}:${chat.id}`;
}

/** Where a chat's attachments are delivered in its own folder. */
const ATTACHMENTS_FOLDER = "attachments";

const lastOf = (last: FilesActivity) => ({ action: last.action, by: last.by, at: last.at, ...(last.previous ? { changes: true } : {}) });

/** The conversation whose replies decide "shared" for a folder (bots' and channels' folders only). */
function conversationOf(ctx: CrewFeatureContext, root: FilesRootKey): string | null {
  if (root === "team") return null;
  const [kind, id] = root.split(":");
  if (kind === "chat") return id!;
  const roster = ctx.roster();
  return (kind === "bot" ? roster.bots.find((bot) => bot.id === id) : roster.channels.find((channel) => channel.id === id))?.conversationId ?? null;
}

async function entries(ctx: CrewFeatureContext, root: FilesRootKey, dir: string): Promise<{ files: FilesEntry[]; folders: string[]; truncated: boolean }> {
  const conversation = conversationOf(ctx, root);
  const [listing, latest, replies, originals] = await Promise.all([walk(dir), storeOf(ctx).latest(root), conversation ? replyText(ctx, conversation) : null,
    root === "team" ? new Map<string, string>() : storeOf(ctx).originals(root)]);
  return {
    folders: listing.folders, truncated: listing.truncated,
    files: listing.files.map((file) => {
      const last = latest.get(file.path);
      return { ...file, ...(last ? { last: lastOf(last) } : {}), ...(replies === null ? {} : { shared: namedIn(replies, file.path) }), ...(originals.has(file.path) ? { original: true } : {}) };
    }),
  };
}

/** The absolute path of an existing regular file of a folder. */
async function fileIn(ctx: CrewFeatureContext, root: FilesRootKey, path: unknown): Promise<{ absolute: string; path: string }> {
  const relative = cleanRelative(path);
  if (!relative) throw new Error("Choose a file.");
  const absolute = await confined((await folderOf(ctx, root)).dir, relative);
  const info = await lstat(absolute).catch(() => null);
  if (!info?.isFile()) throw new Error("This file no longer exists.");
  return { absolute, path: relative };
}

/** A free name in `folder` for `name`, adding " (2)", " (3)"... before the extension. */
async function freeName(dir: string, folder: string, name: string): Promise<string> {
  const extension = extname(name), stem = name.slice(0, name.length - extension.length);
  for (let index = 1; index < 1000; index += 1) {
    const candidate = `${folder ? `${folder}/` : ""}${index === 1 ? name : `${stem} (${index})${extension}`}`;
    if (!await lstat(await confined(dir, candidate)).then(() => true, () => false)) return candidate;
  }
  throw new Error("This folder already has too many files with that name.");
}

async function teamRoom(dir: string, adding: number): Promise<void> {
  if (adding > UPLOAD_LIMIT) throw new Error(`Files up to ${UPLOAD_LIMIT / MB} MB can be uploaded.`);
  const used = (await walk(dir, 100_000)).files.reduce((sum, file) => sum + file.size, 0);
  if (used + adding > TEAM_LIMIT) throw new Error("The team folder is full. Delete some files first.");
}

async function teamFolder(ctx: CrewFeatureContext, folder: unknown): Promise<{ dir: string; folder: string }> {
  const dir = (await folderOf(ctx, "team")).dir;
  const clean = cleanRelative(folder ?? "", "Folder");
  if (clean) {
    const info = await lstat(await confined(dir, clean)).catch(() => null);
    if (!info?.isDirectory()) throw new Error("This folder no longer exists.");
  }
  return { dir, folder: clean };
}

const person = { kind: "person" } as const;

async function library(ctx: CrewFeatureContext, botId: unknown): Promise<FilesLibraryGroup[]> {
  if (typeof botId !== "string") throw new Error("Choose a bot.");
  const own: FilesRootKey = `bot:${botId}`;
  const groups: FilesLibraryGroup[] = [];
  const mine = await folderOf(ctx, rootKey(own));
  groups.push({ root: own, label: "Its folder", files: (await entries(ctx, own, mine.dir)).files });
  for (const [root, paths] of await storeOf(ctx).writtenBy(botId)) {
    if (root === own) continue;
    const folder = await folderOf(ctx, root).catch(() => null);
    if (!folder) continue;
    const files: FilesEntry[] = [];
    const conversation = conversationOf(ctx, root);
    const replies = conversation ? await replyText(ctx, conversation) : null;
    for (const [path, last] of paths) {
      const info = await confined(folder.dir, path).then((absolute) => stat(absolute)).catch(() => null);
      if (info?.isFile()) files.push({ path, size: info.size, modified: info.mtimeMs, last: lastOf(last), ...(replies === null ? {} : { shared: namedIn(replies, path) }) });
    }
    files.sort((a, b) => b.modified - a.modified);
    if (files.length) groups.push({ root, label: root === "team" ? "In Team files" : `In ${folder.label}`, files });
  }
  return groups;
}

const CONVERSATION = /^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/;
function conversationKey(value: unknown): string {
  if (typeof value !== "string" || !CONVERSATION.test(value)) throw new Error("Unknown conversation.");
  return value;
}
function namedPath(value: unknown): string {
  if (typeof value !== "string" || !value.trim() || value.length > 4096 || value.includes("\0")) throw new Error("Choose a file.");
  return value.trim();
}

/** The folder a conversation's files live in: its bot's or channel's when it works there, else the conversation's own. */
async function chatRoot(ctx: CrewFeatureContext, conversationId: string, chat: unknown, dir: string): Promise<FilesRootKey> {
  const roster = ctx.roster();
  const bot = roster.bots.find((entry) => entry.conversationId === conversationId);
  if (bot) return `bot:${bot.id}`;
  const channel = roster.channels.find((entry) => entry.conversationId === conversationId);
  if (channel) return `channel:${channel.id}`;
  const which = chat as { kind?: unknown; id?: unknown } | null;
  if (which && (which.kind === "bot" || which.kind === "channel") && typeof which.id === "string") {
    const root = rootKey(`${which.kind}:${which.id}`);
    const folder = await folderOf(ctx, root).catch(() => null);
    if (folder && folder.dir === dir) return root;
  }
  return `chat:${conversationId}`;
}

const REFUSED = "This file may hold keys, passwords or a browser's saved data, so it is not opened here.";

export const files = defineCrewFeature<FilesApi>({
  id: FILES_FEATURE,
  title: "Files",
  handlers: {
    list: async (ctx, root) => {
      const key = rootKey(root);
      const folder = await folderOf(ctx, key);
      return { root: key, label: folder.label, ...(await entries(ctx, key, folder.dir)), ...(key === "team" ? { limit: TEAM_LIMIT } : {}) };
    },
    library: (ctx, botId) => library(ctx, botId),
    preview: async (ctx, root, path, sheet) => {
      const file = await fileIn(ctx, rootKey(root), path);
      return previewFile(file.absolute, file.path, typeof sheet === "number" ? sheet : 0);
    },
    fullPath: async (ctx, root, path) => (await fileIn(ctx, rootKey(root), path)).absolute,
    changes: async (ctx, root, path) => {
      const key = rootKey(root);
      const file = await fileIn(ctx, key, path);
      const last = (await storeOf(ctx).latest(key)).get(file.path);
      const before = last?.previous ? await readCopy(ctx.dataDir, last.previous) : null;
      const after = await readSmallText(file.absolute);
      return last && before !== null && after !== null ? { before, after, at: last.at, by: last.by } : null;
    },
    original: async (ctx, root, path) => {
      const key = rootKey(root);
      const file = await fileIn(ctx, key, path);
      const copy = key === "team" ? undefined : (await storeOf(ctx).originals(key)).get(file.path);
      const before = copy ? await readOriginal(ctx.dataDir, copy) : null;
      const after = before === null ? null : await readSmallText(file.absolute);
      return before !== null && after !== null ? { before, after } : null;
    },
    folderInfo: (ctx, chat) => folderInfo(ctx, chat),
    pickFolder: async (ctx) => (await ctx.app.pickFiles({ title: "Choose a working folder", folders: true }))[0] ?? null,
    confirmFolder: async (ctx, chat, folder) => {
      const { record } = chatRecord(ctx, chat);
      const choice = folderChoice(folder);
      return ctx.app.confirm(choice.kind === "private" ? `Move ${record.name} to a private folder?` : `Move ${record.name} to ${basename(choice.path)}?`,
        `${record.name} works there from its next message. Files it already made stay where they are.`, "Move");
    },
    folderChanged: async (ctx, chat, folder) => {
      const { chat: which } = chatRecord(ctx, chat);
      const choice = folderChoice(folder);
      if (choice.kind === "project") await rememberFolder(ctx, (await folderInfo(ctx, which)).path);
      ctx.emit("changed", { roots: [rootOfChat(which)] });
    },
    reveal: async (ctx, root, path) => {
      const key = rootKey(root);
      await ctx.app.reveal(path === null ? (await folderOf(ctx, key)).dir : (await fileIn(ctx, key, path)).absolute);
    },
    open: async (ctx, root, path) => {
      const file = await fileIn(ctx, rootKey(root), path);
      if (RUNNABLE.test(file.path)) throw new Error("This kind of file could run a program. Use Show in folder instead.");
      await ctx.app.openPath(file.absolute);
    },
    activity: async (ctx, root) => (await storeOf(ctx).activity(root === null ? null : rootKey(root))).slice(-500).reverse(),
    upload: async (ctx, folderArg) => {
      const { dir, folder } = await teamFolder(ctx, folderArg);
      const picked = await ctx.app.pickFiles({ title: "Upload to Team files", multiple: true });
      const added: string[] = [];
      for (const source of picked) {
        const info = await stat(source);
        if (!info.isFile()) continue;
        await teamRoom(dir, info.size);
        const path = await freeName(dir, folder, cleanName(basename(source)));
        await copyFile(source, await confined(dir, path));
        added.push(path);
      }
      await storeOf(ctx).record(added.map((path) => ({ root: "team", path, action: "uploaded", by: person })));
      if (added.length) ctx.emit("changed", { root: "team" });
      return added;
    },
    uploadBytes: async (ctx, folderArg, name, bytes) => {
      if (!(bytes instanceof Uint8Array)) throw new Error("This file could not be read.");
      const { dir, folder } = await teamFolder(ctx, folderArg);
      await teamRoom(dir, bytes.byteLength);
      const path = await freeName(dir, folder, cleanName(name));
      await writeBytesAtomic(await confined(dir, path), bytes);
      await storeOf(ctx).record([{ root: "team", path, action: "uploaded", by: person }]);
      ctx.emit("changed", { root: "team" });
      return path;
    },
    departmentFolder: async (ctx, id) => {
      const department = (await readDepartmentsFile(dirname(ctx.dataDir)).catch(() => [])).find((entry) => entry.id === id);
      if (!department) throw new Error("This department no longer exists.");
      const { dir } = await teamFolder(ctx, "");
      const path = departmentFolderPath(department.name);
      const absolute = await confined(dir, path);
      if (!await lstat(absolute).then(() => true, () => false)) {
        await mkdir(absolute, { recursive: true, mode: 0o700 });
        ctx.emit("changed", { root: "team" });
      }
      return path;
    },
    makeFolder: async (ctx, parent, name) => {
      const { dir, folder } = await teamFolder(ctx, parent);
      const path = `${folder ? `${folder}/` : ""}${cleanName(name)}`;
      const absolute = await confined(dir, path);
      if (await lstat(absolute).then(() => true, () => false)) throw new Error("Something with this name is already here.");
      await mkdir(absolute, { mode: 0o700 });
      await storeOf(ctx).record([{ root: "team", path, action: "folder", by: person }]);
      ctx.emit("changed", { root: "team" });
      return path;
    },
    rename: async (ctx, pathArg, name) => {
      const dir = (await folderOf(ctx, "team")).dir;
      const path = cleanRelative(pathArg);
      if (!path) throw new Error("Choose a file or folder.");
      const from = await confined(dir, path);
      if (!await lstat(from).then(() => true, () => false)) throw new Error("This file no longer exists.");
      const target = `${path.includes("/") ? `${dirname(path)}/` : ""}${cleanName(name)}`;
      if (target === path) return path;
      const to = await confined(dir, target);
      if (await lstat(to).then(() => true, () => false)) throw new Error("Something with this name is already here.");
      await move(from, to);
      await storeOf(ctx).rename("team", path, target);
      await storeOf(ctx).record([{ root: "team", path: target, from: path, action: "renamed", by: person }]);
      ctx.emit("changed", { root: "team" });
      return target;
    },
    remove: async (ctx, pathArg) => {
      const dir = (await folderOf(ctx, "team")).dir;
      const path = cleanRelative(pathArg);
      if (!path) throw new Error("Choose a file or folder.");
      const absolute = await confined(dir, path);
      const info = await lstat(absolute).catch(() => null);
      if (!info) throw new Error("This file no longer exists.");
      if (!await ctx.app.confirm(`Delete ${basename(path)}?`, info.isDirectory() ? "This deletes the folder and everything in it. This can't be undone." : "This can't be undone.", "Delete")) return false;
      await rm(absolute, { recursive: info.isDirectory(), force: false });
      await storeOf(ctx).record([{ root: "team", path, action: "deleted", by: person }]);
      ctx.emit("changed", { root: "team" });
      return true;
    },
    download: async (ctx, root, path) => {
      const file = await fileIn(ctx, rootKey(root), path);
      const name = basename(file.path);
      const target = await ctx.app.pickSaveTarget({ title: "Save a copy", defaultName: RUNNABLE.test(name) ? `${name}.txt` : name });
      if (!target) return null;
      await copyFile(file.absolute, target);
      return target;
    },
    comments: async (ctx, root) => storeOf(ctx).comments(root === null ? null : rootKey(root)),
    addComment: async (ctx, root, path, line, text, selection) => {
      const file = await fileIn(ctx, rootKey(root), path);
      const comment = await storeOf(ctx).addComment(rootKey(root), file.path, typeof line === "number" ? line : null, text, selection);
      ctx.emit("comments", { root: rootKey(root) });
      return comment;
    },
    chatFile: async (ctx, conversationId, chat, path) => {
      const id = conversationKey(conversationId);
      const dir = await ctx.app.workingDirectory(id);
      const found = await locate(namedPath(path), dir);
      if (found.inside !== null && !found.refused) return { kind: "inside", root: await chatRoot(ctx, id, chat, dir), path: found.inside };
      return { kind: "outside", path: found.path, exists: found.exists, ...(found.refused ? { refused: true as const } : {}) };
    },
    outside: async (ctx, conversationId, path, action) => {
      const found = await locate(namedPath(path), await ctx.app.workingDirectory(conversationKey(conversationId)));
      if (found.refused) throw new Error(REFUSED);
      if (!found.exists) throw new Error("This file no longer exists.");
      switch (action) {
        case "reveal": await ctx.app.reveal(found.path); return null;
        case "open":
          if (RUNNABLE.test(found.path)) throw new Error("This kind of file could run a program. Use Show in folder instead.");
          await ctx.app.openPath(found.path); return null;
        case "save": {
          const name = basename(found.path);
          const target = await ctx.app.pickSaveTarget({ title: "Save this file", defaultName: RUNNABLE.test(name) ? `${name}.txt` : name });
          if (!target) return null;
          await copyFile(found.path, target);
          return target;
        }
        default: throw new Error("Unknown action.");
      }
    },
    saveTable: async (ctx, root, path, sheet) => {
      const file = await fileIn(ctx, rootKey(root), path);
      const preview = await previewFile(file.absolute, file.path, typeof sheet === "number" ? sheet : 0);
      if (preview.kind !== "table") throw new Error("This file is not a table.");
      const stem = basename(file.path).replace(/\.[^.]+$/, "");
      const target = await ctx.app.pickSaveTarget({ title: "Save as CSV", defaultName: `${preview.sheet ? `${stem} - ${preview.sheet}` : stem}.csv` });
      if (!target) return null;
      await writeBytesAtomic(target, Buffer.from(tableCsv(preview.table.rows), "utf8"));
      return target;
    },
    setComment: async (ctx, id, state) => {
      if (state !== "open" && state !== "inserted" && state !== "resolved") throw new Error("Unknown comment state.");
      await storeOf(ctx).updateComment(id, (comment) => ({ ...comment, state }));
    },
    removeComment: async (ctx, id) => { await storeOf(ctx).updateComment(id, () => null); },
    setCanEditTeam: async (ctx, botId, allowed) => {
      if (typeof botId !== "string" || !ctx.roster().bots.some((bot) => bot.id === botId)) throw new Error("This bot no longer exists.");
      await ctx.setExtension({ kind: "bot", id: botId }, allowed === true ? { canEditTeamFiles: true } satisfies FilesBotExtension : undefined);
    },
  },
  instructions: (plan, ctx) => {
    const canEdit = canEditTeam(plan.speaker.extensions);
    return `Team files: ${teamFilesDir(ctx)} is one folder shared by everyone on the team. Read it with team_files_list and team_files_read. `
      + (canEdit ? "You may add or change files there with team_files_write; files in templates/ stay read-only." : "It is read-only for you: if something there should change, tell the person.");
  },
  // A teammate runs with the lead's tools but never inherits the lead's permission to edit team
  // files: it writes only when its own setting allows it (and the lead's run carries the tool).
  teammateExcludedTools: (plan, teammate) => (canEditTeam(teammate.extensions) ? undefined : ["team_files_write"]),
  teammateInstructions: (plan, teammate) => (canEditTeam(plan.speaker.extensions) && !canEditTeam(teammate.extensions)
    ? "The team files are read-only for you: if something there should change, say so in your answer." : undefined),
  tools: (plan, ctx) => {
    speakers.set(plan.conversationId, { id: plan.speaker.id, name: plan.speaker.name });
    return teamTools(ctx, canEditTeam(plan.speaker.extensions), async (path, action, before) => {
      watches.get(plan.conversationId)?.recorded.add(path);
      const previous = before !== null ? await keepCopy(ctx.dataDir, before) : undefined;
      await storeOf(ctx).record([{ root: "team", path, action, by: { kind: "bot", id: plan.speaker.id, name: plan.speaker.name }, conversationId: plan.conversationId, ...(previous ? { previous } : {}) }]);
      ctx.emit("changed", { root: "team" });
    });
  },
  onRunStart: async (run, ctx) => {
    const roster = ctx.roster();
    const speaker = speakers.get(run.conversationId)
      ?? (run.chat.kind === "bot" ? roster.bots.filter((bot) => bot.id === run.chat.id).map((bot) => ({ id: bot.id, name: bot.name }))[0] : undefined);
    if (!speaker) return;
    const roots: FilesRootKey[] = [rootOfChat(run.chat), "team"];
    const folders = await Promise.all(roots.map(async (root) => {
      const { dir } = await folderOf(ctx, root);
      const before = await snapshot(dir);
      return { root, dir, before, texts: await captureTexts(dir, [...before.keys()]) };
    }));
    // Attachments the person just sent: keep each one's text as sent, before the bot can change it.
    const chatFolder = folders[0]!;
    const known = await storeOf(ctx).originals(chatFolder.root);
    const fresh = new Map<string, string>();
    for (const [path, text] of chatFolder.texts) if (path.startsWith(`${ATTACHMENTS_FOLDER}/`) && !known.has(path)) fresh.set(path, await keepOriginal(ctx.dataDir, text));
    await storeOf(ctx).keepOriginals(chatFolder.root, fresh);
    watches.set(run.conversationId, { speaker, conversationId: run.conversationId, folders, recorded: new Set() });
  },
  onRunEnd: async (run, ctx) => {
    const watch = watches.get(run.conversationId);
    if (!watch) return;
    watches.delete(run.conversationId);
    const by = { kind: "bot" as const, id: watch.speaker.id, name: watch.speaker.name };
    const changes: Omit<FilesActivity, "id" | "at">[] = [];
    for (const folder of watch.folders) {
      // A file written just before the run started is compared by content too (the settled-file stamp).
      const diff = diffSnapshots(folder.before, await snapshot(folder.dir, Date.now(), unsettledPaths(folder.before)));
      const skip = (path: string) => folder.root === "team" && watch.recorded.has(path);
      for (const [action, paths] of [["created", diff.created], ["changed", diff.changed], ["deleted", diff.deleted]] as const) {
        for (const path of paths) {
          if (skip(path)) continue;
          const earlier = action === "changed" ? folder.texts.get(path) : undefined;
          const previous = earlier !== undefined ? await keepCopy(ctx.dataDir, earlier) : undefined;
          changes.push({ root: folder.root, path, action, by, conversationId: watch.conversationId, ...(previous ? { previous } : {}) });
        }
      }
    }
    await storeOf(ctx).record(changes);
    if (changes.length) ctx.emit("changed", { roots: [...new Set(changes.map((change) => change.root))] });
  },
  onRemoved: async (kind, record, ctx) => {
    const root: FilesRootKey = `${kind}:${record.id}`;
    const originals = [...(await storeOf(ctx).originals(root)).values()];
    await storeOf(ctx).forget(root);
    await dropOriginals(ctx.dataDir, originals);
  },
});

function canEditTeam(extensions: Record<string, unknown>): boolean {
  return (extensions[FILES_FEATURE] as FilesBotExtension | undefined)?.canEditTeamFiles === true;
}
