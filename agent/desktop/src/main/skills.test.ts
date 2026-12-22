import { mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, beforeEach, expect, it } from "vitest";
import { DesktopSkills, readSkillFile } from "./skills.js";
import { ConversationStore } from "./storage.js";

let root: string, store: ConversationStore, library: DesktopSkills, first: string, second: string;
const draft = { name: "review", description: "Review the changes.", instructions: "Report one observation." };
beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), "exp-skill-library-"));
  store = new ConversationStore(join(root, "conversations"));
  await store.load();
  first = (await store.create(root)).id;
  second = (await store.create(root)).id;
  library = new DesktopSkills(store, resolve("../skills"));
});
afterEach(async () => { await rm(root, { recursive: true, force: true }); });

it("keeps chat skills with their conversation and all-chat skills across restarts", async () => {
  await library.save(first, "chat", draft, true);
  await library.save(null, "app", { ...draft, instructions: "Global instructions." }, true);
  const reopened = new DesktopSkills(store, resolve("../skills"));
  expect((await reopened.list(first)).filter((item) => item.name === "review").map((item) => item.scope)).toEqual(["chat", "app"]);
  expect((await reopened.list(second)).filter((item) => item.name === "review").map((item) => item.scope)).toEqual(["app"]);
  const directory = join(root, "run"); await mkdir(directory);
  const paths = await library.forRun(first, directory, { scope: "app", name: "review" });
  await library.save(first, "app", { ...draft, instructions: "Edited instructions." }, false);
  expect((await readSkillFile(paths[0]!)).instructions).toBe("Global instructions.");
  await store.deleteConversation(first);
  expect((await library.read(null, { scope: "app", name: "review" })).instructions).toBe("Edited instructions.");
  await library.remove(null, { scope: "app", name: "review" });
  expect(await library.list(null)).toEqual(expect.arrayContaining([expect.objectContaining({ name: "pdf", scope: "builtin" })]));
  await expect(library.read(null, { scope: "app", name: "review" })).rejects.toThrow();
});

it("rejects duplicate creates, path names, changed libraries, and edits to built-ins", async () => {
  const creates = await Promise.allSettled([library.save(first, "chat", draft, true), library.save(first, "chat", draft, true)]);
  expect(creates.filter((result) => result.status === "fulfilled")).toHaveLength(1);
  await expect(library.save(null, "chat", draft, true)).rejects.toThrow("conversation");
  await expect(library.save(null, "app", { ...draft, name: "../elsewhere" }, true)).rejects.toThrow("name");
  await expect(library.remove(null, { scope: "builtin", name: "pdf" })).rejects.toThrow("read-only");
  await symlink(root, join(root, "skills"));
  await expect(library.save(null, "app", draft, true)).rejects.toThrow("directory");
});

it("reads standard multiline frontmatter and explicitly copies just the Markdown instructions", async () => {
  const file = join(root, "SKILL.md");
  await writeFile(file, '---\r\nname: notes\r\ndescription: >-\r\n  Summarize the\r\n  current chat.\r\ndisable-model-invocation: true\r\n---\r\n\r\nUse Markdown.');
  const imported = await readSkillFile(file);
  expect(imported).toEqual({ name: "notes", description: "Summarize the current chat.", instructions: "Use Markdown.", manualOnly: true });
  await library.save(first, "app", imported, true);
  expect((await library.read(first, { scope: "app", name: "notes" })).manualOnly).toBe(true);
  await library.remove(first, { scope: "app", name: "notes" });
  expect(await readFile(file, "utf8")).toContain("Use Markdown.");
  const alias = join(root, "alias.md"); await symlink(file, alias);
  await expect(readSkillFile(alias)).rejects.toThrow();
});

it("loads categories from skill metadata and preserves a user's category across edits", async () => {
  const imported = join(root, "portable.md");
  await writeFile(imported, "---\nname: review\ndescription: Review changes.\nmetadata:\n  category: coding\n---\nRead the diff.");
  await library.save(null, "app", await readSkillFile(imported), true);
  const appSkill = { name: "review", scope: "app" } as const;
  expect(await library.list(null)).toEqual(expect.arrayContaining([
    expect.objectContaining({ ...appSkill, category: "coding" }),
    expect.objectContaining({ name: "ci-runners-migration", scope: "builtin", category: "coding" }),
    expect.objectContaining({ name: "pdf", scope: "builtin", category: "documents-data" }),
  ]));
  await library.save(null, "app", { ...await library.read(null, appSkill), category: "documents-data" }, false);
  expect((await library.read(null, appSkill)).category).toBe("documents-data");
  await library.save(null, "app", draft, false);
  expect((await library.read(null, appSkill)).category).toBeUndefined();
});

it("leaves hidden bundled skills out of the lists and out of runs, while an installed copy still loads", async () => {
  library.hideBuiltins(new Set(["ci-runners-migration"]));
  expect((await library.list(null)).map((skill) => skill.name)).not.toContain("ci-runners-migration");
  expect(library.hiddenBuiltins()).toEqual(["ci-runners-migration"]);
  await expect(library.read(null, { scope: "builtin", name: "ci-runners-migration" })).rejects.toThrow("no longer exists");
  await library.save(null, "app", { ...draft, name: "ci-runners-migration" }, true);
  expect(await library.list(null)).toEqual(expect.arrayContaining([expect.objectContaining({ name: "ci-runners-migration", scope: "app" })]));
});
