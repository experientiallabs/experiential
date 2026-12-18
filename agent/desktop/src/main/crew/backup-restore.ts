import { cp, lstat, mkdir, readdir, readFile, rename, rm } from "node:fs/promises";
import { join } from "node:path";
import type { Conversation } from "../../shared.js";
import { migrateRoster } from "../crew-roster.js";
import { ConversationStore, checkedId, writeJson } from "../storage.js";
import { profilePaths, READY_FILE, type ProfilePaths, type StagedRestore } from "./backup.js";

/** What the last restore did, for the backup settings to show once. */
export interface RestoreOutcome { at: number; ok: boolean; message: string; bots?: number; channels?: number }
export const OUTCOME_FILE = "outcome.json";

const exists = (path: string) => lstat(path).then(() => true, (error: NodeJS.ErrnoException) => {
  if (error.code === "ENOENT") return false;
  throw error;
});

async function readIndex(paths: ProfilePaths): Promise<Conversation[]> {
  try { return JSON.parse(await readFile(join(paths.conversations, "index.json"), "utf8")) as Conversation[]; }
  catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return []; throw error; }
}

/** The conversations of the Crew roster on disk now; an unreadable roster has none. */
async function currentCrewIds(paths: ProfilePaths): Promise<Set<string>> {
  try {
    const roster = migrateRoster(JSON.parse(await readFile(join(paths.crew, "roster.json"), "utf8")));
    return new Set([...roster.bots.map((bot) => bot.conversationId), ...roster.channels.map((channel) => channel.conversationId)]);
  } catch { return new Set(); }
}

/** Moves, recorded so a failure can put each one back. */
class Moves {
  private readonly done: [string, string][] = [];
  async move(from: string, to: string): Promise<void> {
    if (!await exists(from)) return;
    await mkdir(join(to, ".."), { recursive: true, mode: 0o700 });
    await rename(from, to).catch(async (error: NodeJS.ErrnoException) => {
      // A private folder in the system's temp directory may be on another disk.
      if (error.code !== "EXDEV") throw error;
      await cp(from, to, { recursive: true, verbatimSymlinks: true, errorOnExist: true, force: false });
      await rm(from, { recursive: true, force: true });
    });
    this.done.push([from, to]);
  }
  async undo(): Promise<void> {
    for (const [from, to] of this.done.reverse()) {
      await rm(from, { recursive: true, force: true }).catch(() => {});
      await this.moveBack(to, from).catch(() => {});
    }
  }
  private async moveBack(from: string, to: string): Promise<void> {
    await rename(from, to).catch(async (error: NodeJS.ErrnoException) => {
      if (error.code !== "EXDEV") throw error;
      await cp(from, to, { recursive: true, verbatimSymlinks: true });
      await rm(from, { recursive: true, force: true });
    });
  }
}

/**
 * Swaps a staged restore in, before the app opens its conversations: the current Crew profile
 * (roster and feature data, its conversations and their private folders, the app's skills) moves
 * aside, the backup moves in, and the result must load as the app loads it. Any failure puts the
 * previous profile back. The previous profile is removed only after the swap succeeded.
 * Never throws: the outcome is written for the backup settings to show.
 */
export async function applyStagedRestore(appData: string, tempBase?: string): Promise<RestoreOutcome | null> {
  const paths = profilePaths(appData);
  const staged = join(paths.restore, "staged");
  const previous = join(paths.restore, "previous");
  let ready: StagedRestore;
  try { ready = JSON.parse(await readFile(join(staged, READY_FILE), "utf8")) as StagedRestore; }
  catch {
    // A half-staged restore (no marker) or a leftover from a finished one.
    await rm(staged, { recursive: true, force: true }).catch(() => {});
    await rm(previous, { recursive: true, force: true }).catch(() => {});
    return null;
  }
  const moves = new Moves();
  const record = async (outcome: RestoreOutcome) => {
    await mkdir(paths.restore, { recursive: true, mode: 0o700 }).catch(() => {});
    await writeJson(join(paths.restore, OUTCOME_FILE), outcome).catch(() => {});
    return outcome;
  };
  const index = await readIndex(paths).catch(() => null);
  let indexReplaced = false;
  try {
    if (!index) throw new Error("The conversation list could not be read.");
    await rm(previous, { recursive: true, force: true });
    const restored = ready.manifest.conversations;
    const restoredIds = new Set(restored.map((row) => checkedId(row.id)));
    // The current roster's conversations, and any copy of a backed-up one left behind (ids are random, so a
    // match is the same conversation, for example after the roster file was lost): both move aside.
    const oldCrew = new Set([...await currentCrewIds(paths), ...index.map((row) => row.id).filter((id) => restoredIds.has(id))]);
    // The old profile's private folders, found where the app keeps them.
    const before = new ConversationStore(paths.conversations, tempBase);
    await before.load();
    const oldTemporary = index.filter((row) => oldCrew.has(row.id) && row.temporary).map((row) => row.id);
    const oldWorkspaces = new Map<string, string>();
    for (const id of oldTemporary) oldWorkspaces.set(id, await before.workingDirectory(id));

    await moves.move(paths.crew, join(previous, "crew"));
    await moves.move(paths.skills, join(previous, "skills"));
    for (const id of oldCrew) await moves.move(join(paths.conversations, checkedId(id)), join(previous, "conversations", id));
    for (const [id, path] of oldWorkspaces) await moves.move(path, join(previous, "workspaces", id));
    await moves.move(join(staged, "crew"), paths.crew);
    await moves.move(join(staged, "skills"), paths.skills);
    for (const id of restoredIds) {
      if (await exists(join(paths.conversations, id))) throw new Error("A conversation folder of the backup is in the way.");
      await moves.move(join(staged, "conversations", id), join(paths.conversations, id));
      // A conversation with no saved files still needs its folders.
      await mkdir(join(paths.conversations, id, "runs"), { recursive: true, mode: 0o700 });
    }
    await mkdir(paths.crew, { recursive: true, mode: 0o700 });
    const next = [...restored.map((row) => ({ ...row })), ...index.filter((row) => !oldCrew.has(row.id))];
    await moves.move(join(paths.conversations, "index.json"), join(previous, "index.json"));
    indexReplaced = true;
    await writeJson(join(paths.conversations, "index.json"), next);
    // The swapped profile must load exactly as the app will load it.
    const after = new ConversationStore(paths.conversations, tempBase);
    await after.load();
    migrateRoster(JSON.parse(await readFile(join(paths.crew, "roster.json"), "utf8").catch(() => "{\"version\":2,\"bots\":[],\"channels\":[]}")));
    for (const row of restored.filter((entry) => entry.temporary)) {
      const workspace = await after.workingDirectory(row.id);
      const source = join(staged, "workspaces", row.id);
      if (!await exists(source)) continue;
      for (const name of await readdir(source)) await moves.move(join(source, name), join(workspace, name));
    }
  } catch (error) {
    if (indexReplaced) await rm(join(paths.conversations, "index.json"), { force: true }).catch(() => {});
    await moves.undo();
    await rm(staged, { recursive: true, force: true }).catch(() => {});
    return record({ at: Date.now(), ok: false, message: `The backup was not restored, and your profile was kept: ${(error as Error).message}` });
  }
  await rm(staged, { recursive: true, force: true }).catch(() => {});
  await rm(previous, { recursive: true, force: true }).catch(() => {});
  return record({ at: Date.now(), ok: true, message: "Backup restored.", bots: ready.manifest.bots.length, channels: ready.manifest.channels.length });
}
