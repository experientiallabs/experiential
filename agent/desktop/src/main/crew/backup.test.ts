import { randomUUID } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { CrewRoster } from "../../shared.js";
import { ConversationStore } from "../storage.js";
import { archivePath, backupEncrypted, openBackup, readZip, sealBackup, writeZip } from "./backup-archive.js";
import { applyStagedRestore, OUTCOME_FILE } from "./backup-restore.js";
import { checkBackup, collectBackup, pendingRestore, profilePaths, stageRestore, writeBackup } from "./backup.js";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function temp(): Promise<string> { const root = await mkdtemp(join(tmpdir(), "crew-backup-")); roots.push(root); return root; }

describe("backup archive", () => {
  it("round-trips files through zip, with and without a password", async () => {
    const entries = [{ path: "a.txt", data: Buffer.from("hello") }, { path: "dir/b.bin", data: Buffer.alloc(5000, 7) }, { path: "empty", data: Buffer.alloc(0) }];
    const zip = writeZip(entries);
    expect(readZip(zip).map((entry) => [entry.path, entry.data.toString("hex")])).toEqual(entries.map((entry) => [entry.path, entry.data.toString("hex")]));
    const plain = await sealBackup(zip, null);
    expect(backupEncrypted(plain)).toBe(false);
    expect(await openBackup(plain, null)).toEqual(zip);
    const sealed = await sealBackup(zip, "correct horse");
    expect(backupEncrypted(sealed)).toBe(true);
    expect(sealed.includes(Buffer.from("hello"))).toBe(false);
    expect(await openBackup(sealed, "correct horse")).toEqual(zip);
    await expect(openBackup(sealed, "wrong password")).rejects.toThrow("password is wrong");
    await expect(openBackup(sealed, null)).rejects.toThrow("Enter its password");
    const tampered = Buffer.from(sealed); tampered[tampered.length - 30]! ^= 1;
    await expect(openBackup(tampered, "correct horse")).rejects.toThrow("password is wrong, or the backup file was changed");
  });

  it("refuses unsafe names, damaged data and other files", () => {
    for (const path of ["../x", "/abs", "a/../b", "a//b", "a\\b", ""]) expect(() => archivePath(path)).toThrow("unsafe");
    const zip = writeZip([{ path: "a.txt", data: Buffer.from("hello hello hello hello") }]);
    const damaged = Buffer.from(zip); damaged[36]! ^= 0xff;
    expect(() => readZip(damaged)).toThrow("damaged");
    expect(() => backupEncrypted(Buffer.from("PK\x03\x04"))).toThrow("not an Exp Desktop Crew backup");
  });
});

function bot(name: string, conversationId: string) {
  return { id: randomUUID(), name, role: "", personality: "", model: "experiential-large", color: "green", avatar: { kind: "initial" }, pinned: false, hidden: false, unread: false, conversationId, createdAt: Date.now(), extensions: {} };
}

/** A profile with one bot (a private conversation with a run log and a file) and one plain chat. */
async function profile(root: string, tempBase: string) {
  const paths = profilePaths(root);
  const store = new ConversationStore(paths.conversations, tempBase);
  await store.load();
  const crewChat = await store.newConversation();
  const plain = await store.newConversation();
  crewChat.runs.push(randomUUID());
  crewChat.title = "Ada";
  await store.save();
  await mkdir(join(paths.conversations, crewChat.id, "runs", crewChat.runs[0]!), { recursive: true });
  await writeFile(join(paths.conversations, crewChat.id, "runs", crewChat.runs[0]!, "events.jsonl"), "{\"type\":\"text\"}\n");
  await writeFile(join(await store.workingDirectory(crewChat.id), "notes.md"), "private file");
  const roster = { version: 2, bots: [bot("Ada", crewChat.id)], channels: [] };
  await mkdir(join(paths.crew, "share"), { recursive: true });
  await writeFile(join(paths.crew, "roster.json"), JSON.stringify(roster));
  await writeFile(join(paths.crew, "share", "templates.json"), "[]");
  await writeFile(join(paths.crew, "share", "control.json"), "{\"socket\":\"x\"}");
  await mkdir(paths.skills, { recursive: true });
  await writeFile(join(paths.skills, "tidy.md"), "---\nname: tidy\ndescription: x\n---\n\nTidy.\n");
  return { paths, store, crewChat, plain, roster: roster as unknown as CrewRoster };
}

describe("whole-profile backup and restore", () => {
  it("exports, checks, stages and swaps the profile in on the next start", async () => {
    const root = await temp();
    const tempBase = await temp();
    const { paths, store, crewChat, plain, roster } = await profile(root, tempBase);
    const collected = await collectBackup(paths, roster, "1.0.0", (id) => store.get(id).workspace);
    const names = collected.entries.map((entry) => entry.path);
    expect(names).toContain("crew/roster.json");
    expect(names).toContain("crew/share/templates.json");
    expect(names).not.toContain("crew/share/control.json");
    expect(names).toContain("skills/tidy.md");
    expect(names).toContain(`workspaces/${crewChat.id}/notes.md`);
    expect(names.some((name) => name.includes(plain.id))).toBe(false);
    const file = join(root, "out.crewbackup");
    await writeBackup(file, collected, "a long password");

    // The profile changes after the backup: the bot and its conversation are gone and another skill appears.
    await writeFile(join(paths.crew, "roster.json"), JSON.stringify({ version: 2, bots: [], channels: [] }));
    await store.deleteConversation(crewChat.id);
    await writeFile(join(paths.skills, "other.md"), "---\nname: other\ndescription: y\n---\n\nOther.\n");
    const bytes = await readFile(file);
    await expect(checkBackup(bytes, "nope nope")).rejects.toThrow("password is wrong");
    const checked = await checkBackup(bytes, "a long password");
    expect(checked.manifest.bots).toEqual(["Ada"]);
    await stageRestore(paths, checked);
    expect((await pendingRestore(paths))?.manifest.bots).toEqual(["Ada"]);

    const outcome = await applyStagedRestore(root, tempBase);
    expect(outcome?.ok).toBe(true);
    expect(JSON.parse(await readFile(join(paths.crew, "roster.json"), "utf8")).bots[0].name).toBe("Ada");
    expect(await readdir(paths.skills)).toEqual(["tidy.md"]);
    const after = new ConversationStore(paths.conversations, tempBase);
    await after.load();
    expect(after.conversations.map((row) => row.id).sort()).toEqual([crewChat.id, plain.id].sort());
    expect(await readFile(join(await after.workingDirectory(crewChat.id), "notes.md"), "utf8")).toBe("private file");
    expect(await readFile(join(paths.conversations, crewChat.id, "runs", crewChat.runs[0]!, "events.jsonl"), "utf8")).toBe("{\"type\":\"text\"}\n");
    expect(await pendingRestore(paths)).toBeNull();
    expect(await readdir(paths.restore)).toEqual([OUTCOME_FILE]);
  });

  it("replaces a copy of a backed-up conversation left behind by a lost roster", async () => {
    const root = await temp();
    const tempBase = await temp();
    const { paths, store, crewChat, roster } = await profile(root, tempBase);
    const file = join(root, "out.crewbackup");
    await writeBackup(file, await collectBackup(paths, roster, "1.0.0", (id) => store.get(id).workspace), null);
    await rm(paths.crew, { recursive: true });
    await writeFile(join(paths.conversations, crewChat.id, "session.jsonl"), "changed after the backup");
    await stageRestore(paths, await checkBackup(await readFile(file), null));
    expect((await applyStagedRestore(root, tempBase))?.ok).toBe(true);
    const after = new ConversationStore(paths.conversations, tempBase);
    await after.load();
    expect(after.conversations.filter((row) => row.id === crewChat.id)).toHaveLength(1);
    await expect(readFile(join(paths.conversations, crewChat.id, "session.jsonl"), "utf8")).rejects.toThrow();
    expect(JSON.parse(await readFile(join(paths.crew, "roster.json"), "utf8")).bots).toHaveLength(1);
  });

  it("puts the previous profile back when the swapped one does not load", async () => {
    const root = await temp();
    const tempBase = await temp();
    const { paths, store, roster } = await profile(root, tempBase);
    const file = join(root, "out.crewbackup");
    await writeBackup(file, await collectBackup(paths, roster, "1.0.0", (id) => store.get(id).workspace), null);
    const checked = await checkBackup(await readFile(file), null);
    await stageRestore(paths, checked);
    // A damaged staged roster: the swap must fail and leave the current profile in place.
    await writeFile(join(paths.restore, "staged", "crew", "roster.json"), "{");
    const before = await readFile(join(paths.crew, "roster.json"), "utf8");
    const outcome = await applyStagedRestore(root, tempBase);
    expect(outcome?.ok).toBe(false);
    expect(outcome?.message).toContain("your profile was kept");
    expect(await readFile(join(paths.crew, "roster.json"), "utf8")).toBe(before);
    expect(await readdir(paths.skills)).toEqual(["tidy.md"]);
    const reloaded = new ConversationStore(paths.conversations, tempBase);
    await reloaded.load();
    expect(reloaded.conversations).toHaveLength(2);
  });
});
