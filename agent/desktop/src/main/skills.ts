import { randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { link, lstat, mkdir, open, readdir, rename, unlink, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { parse } from "yaml";
import { skillCategory, type SkillDraft, type SkillRef, type SkillScope, type SkillSummary } from "../shared.js";
import { checkedText, ConversationStore, readBytes } from "./storage.js";

const NAME = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const MAX_BYTES = 96 * 1024;
const MAX_SKILLS = 64;
type SkillFile = SkillRef & { path: string };

function skillName(name: unknown): string {
  if (typeof name !== "string" || name.length > 64 || !NAME.test(name)) {
    throw new Error("Use a skill name of up to 64 lowercase letters, numbers, and hyphens.");
  }
  return name;
}

function validate(draft: SkillDraft): SkillDraft {
  const category = skillCategory(draft?.category);
  return { name: skillName(draft?.name), description: checkedText(draft?.description, 1024, "Description").trim(),
    instructions: checkedText(draft?.instructions, 20_000, "Instructions").trim(), ...(category && { category }),
    ...(draft?.manualOnly === true ? { manualOnly: true } : {}) };
}

/** Accept a single Markdown skill. No neighboring files or executable hooks are imported. */
export async function readSkillFile(path: string): Promise<SkillDraft> {
  const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const info = await file.stat();
    if (!info.isFile() || info.size > MAX_BYTES) throw new Error("Choose a Markdown skill smaller than 96 KB.");
    const bytes = await readBytes(file, info.size + 1);
    if (bytes.length > MAX_BYTES) throw new Error("Choose a Markdown skill smaller than 96 KB.");
    const text = bytes.toString("utf8").replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
    const match = /^---\n([\s\S]*?)\n---(?:\n|$)/.exec(text);
    if (!match) throw new Error("A SKILL.md file needs name and description fields in its frontmatter.");
    const metadata = parse(match[1]!, { maxAliasCount: 0 });
    return validate({ name: metadata?.name, description: metadata?.description, instructions: text.slice(match[0].length), category: metadata?.metadata?.category,
      ...(metadata?.["disable-model-invocation"] === true ? { manualOnly: true } : {}) });
  } finally { await file.close(); }
}

/** A skill draft as SKILL.md text, the one format every library stores. */
export function markdown({ name, description, instructions, manualOnly, category }: SkillDraft): string {
  const metadata = category ? `metadata:\n  category: ${category}\n` : "";
  return `---\nname: ${JSON.stringify(name)}\ndescription: ${JSON.stringify(description)}\n${metadata}${manualOnly ? "disable-model-invocation: true\n" : ""}---\n\n${instructions}\n`;
}

export class DesktopSkills {
  private writing: Promise<void> = Promise.resolve();
  private appFilter: (id: string) => Promise<ReadonlySet<string>> = async () => new Set();
  constructor(private readonly store: ConversationStore, private readonly bundled: string) {}

  private hidden: ReadonlySet<string> = new Set();
  /**
   * Leaves bundled skills out of the lists and out of every run (Crew drops the developer and test
   * skills from its defaults). A copy someone installs into a library is theirs and still loads.
   */
  hideBuiltins(names: ReadonlySet<string>): void { this.hidden = names; }
  /** Bundled skills a run leaves out (`--without-skill`). */
  hiddenBuiltins(): string[] { return [...this.hidden]; }

  /** Lets Crew turn single all-chat skills off for one conversation's runs; a skill chosen to launch still runs. */
  excludeAppSkills(filter: (id: string) => Promise<ReadonlySet<string>>): void { this.appFilter = filter; }

  private folder(id: string | null, scope: SkillScope): string {
    if (scope === "builtin") return this.bundled;
    if (scope === "app") return join(dirname(this.store.root), "skills");
    if (scope !== "chat" || id === null) throw new Error("Choose a conversation for this skill.");
    const thread = this.store.get(id);
    if (thread.archived) throw new Error("Restore this chat to manage its skills.");
    return join(this.store.directory(thread.id), "skills");
  }

  private async files(id: string | null, scope: SkillScope): Promise<SkillFile[]> {
    const folder = this.folder(id, scope);
    const info = await lstat(folder).catch((error: NodeJS.ErrnoException) => {
      if (error.code !== "ENOENT" || scope === "builtin") throw error;
    });
    if (!info) return [];
    if (!info.isDirectory()) throw new Error("The skill library must be a directory.");
    const entries = await readdir(folder, { withFileTypes: true });
    const files: SkillFile[] = [];
    for (const entry of entries) {
      const builtin = scope === "builtin";
      if (builtin ? !entry.isDirectory() : !entry.isFile() || !entry.name.endsWith(".md")) continue;
      const name = builtin ? entry.name : entry.name.slice(0, -3);
      if (builtin && this.hidden.has(name)) continue;
      if (name.length <= 64 && NAME.test(name)) files.push({ name, scope, path: builtin ? join(folder, name, "SKILL.md") : join(folder, entry.name) });
    }
    return files.sort((a, b) => a.name.localeCompare(b.name));
  }

  private async find(id: string | null, ref: SkillRef): Promise<SkillFile> {
    const name = skillName(ref?.name);
    const found = (await this.files(id, ref.scope)).find((file) => file.name === name);
    if (!found) throw new Error("This skill no longer exists.");
    return found;
  }

  async list(id: string | null): Promise<SkillSummary[]> {
    const groups = await Promise.all([id ? this.files(id, "chat") : [], this.files(id, "app"), this.files(id, "builtin")]);
    return Promise.all(groups.flat().map(async ({ name, scope, path }) => {
      const { description, category } = await readSkillFile(path);
      return { name, scope, description, category };
    }));
  }

  /** The app library's skills one conversation's runs load: its Crew exclusions applied. */
  async sharedFor(id: string): Promise<SkillSummary[]> {
    const off = await this.appFilter(id);
    return (await this.list(id)).filter((entry) => entry.scope === "app" && !off.has(entry.name));
  }

  /** Where a skill's file is, for a bot told where to read it. */
  async pathOf(id: string | null, ref: SkillRef): Promise<string> {
    return (await this.find(id, ref)).path;
  }

  async read(id: string | null, ref: SkillRef): Promise<SkillDraft> {
    return readSkillFile((await this.find(id, ref)).path);
  }

  private edit(operation: () => Promise<void>): Promise<void> {
    const next = this.writing.then(operation);
    this.writing = next.catch(() => {});
    return next;
  }

  save(id: string | null, scope: SkillScope, input: SkillDraft, create: boolean): Promise<void> {
    return this.edit(async () => {
      if ((scope !== "chat" && scope !== "app") || typeof create !== "boolean") throw new Error("Choose an editable skill library.");
      const draft = validate(input);
      const folder = this.folder(id, scope);
      const files = await this.files(id, scope);
      if (create && files.some((file) => file.name === draft.name)) throw new Error("A skill with this name already exists in this library.");
      if (create && files.length >= MAX_SKILLS) throw new Error(`This library holds up to ${MAX_SKILLS} skills.`);
      if (!create && !files.some((file) => file.name === draft.name)) throw new Error("This skill no longer exists.");
      await mkdir(folder, { mode: 0o700 }).catch((error: NodeJS.ErrnoException) => { if (error.code !== "EEXIST") throw error; });
      if (!(await lstat(folder)).isDirectory()) throw new Error("The skill library must be a directory.");
      const path = join(folder, `${draft.name}.md`);
      const temp = join(folder, `.${randomUUID()}.tmp`);
      await writeFile(temp, markdown(draft), { mode: 0o600, flag: "wx" });
      try {
        if (create) await link(temp, path);
        else await rename(temp, path);
      } finally { await unlink(temp).catch((error: NodeJS.ErrnoException) => { if (error.code !== "ENOENT") throw error; }); }
    });
  }

  remove(id: string | null, ref: SkillRef): Promise<void> {
    return this.edit(async () => {
      if (ref?.scope !== "chat" && ref?.scope !== "app") throw new Error("Built-in skills are read-only.");
      await unlink((await this.find(id, ref)).path);
    });
  }

  /** The explicit selection wins a name collision, followed by this chat, then the app. */
  async forRun(id: string, directory: string, selected?: SkillRef): Promise<string[]> {
    const off = await this.appFilter(id);
    const files = [...await this.files(id, "chat"), ...(await this.files(id, "app")).filter((file) => !off.has(file.name))];
    const paths = new Map<string, string>();
    if (selected !== undefined) {
      const file = await this.find(id, selected);
      let path = file.path;
      if (file.scope !== "builtin") {
        // Freeze the clicked instructions so editing or deleting the skill cannot change an in-flight launch.
        path = join(directory, "skill.md");
        await writeFile(path, markdown(await readSkillFile(file.path)), { mode: 0o600, flag: "wx" });
      }
      paths.set(file.name, path);
    }
    for (const file of files) if (!paths.has(file.name)) paths.set(file.name, file.path);
    return [...paths.values()];
  }
}

/** A SKILL.md text already in memory (a plugin's or another app's), checked like an imported file. */
export function parseSkillMarkdown(source: string): SkillDraft {
  if (Buffer.byteLength(source) > MAX_BYTES) throw new Error("The skill is larger than 96 KB.");
  const text = source.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  const match = /^---\n([\s\S]*?)\n---(?:\n|$)/.exec(text);
  if (!match) throw new Error("The SKILL.md file needs name and description fields in its frontmatter.");
  const metadata = parse(match[1]!, { maxAliasCount: 0 });
  return validate({ name: metadata?.name, description: metadata?.description, instructions: text.slice(match[0].length), category: metadata?.metadata?.category,
    ...(metadata?.["disable-model-invocation"] === true ? { manualOnly: true } : {}) });
}
