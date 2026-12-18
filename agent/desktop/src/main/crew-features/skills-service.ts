import type { CrewChat, SkillDraft } from "../../shared.js";
import { foundSources, scanSource, type FoundSkill, type FoundSource } from "./skills-found.js";
import { describeLeftOut, readFolder, splitIntoSkills, type ImportResult, type IncomingFile } from "./skills-import.js";
import { SkillsStore, type Origin, type Place, type Stored } from "./skills-store.js";
import { checkDraft, checkFilePath, checkName, joinSkillFiles, normalizeName, parseSkillText, scanWarnings, skillFiles, skillText, type SkillFileText } from "./skills-text.js";
import type { CrewFeatureContext } from "./types.js";

/** One skill as the renderer shows it. */
export interface SkillItem {
  key: string;
  location: string;
  name: string;
  description: string;
  origin: Origin;
  /** In a writable place: loaded into runs. A library skill in a bot's list: on for that bot. */
  on: boolean;
  /** Imported and proposed skills start unreviewed; enabling one first shows the review dialog. */
  reviewed: boolean;
  readOnly: boolean;
  warnings: string[];
  files: string[];
  source?: string;
  manualOnly?: boolean;
  /** For a library skill: each bot's and channel's state. */
  availability?: { location: string; label: string; state: "on" | "off" | "unassigned" }[];
}
export interface FinderFolder { location: string; label: string; group: "library" | "bots" | "channels" | "locations"; count: number; readOnly: boolean; path?: string; linked?: boolean; botId?: string }
export interface Snapshot { folders: FinderFolder[]; items: SkillItem[]; undo: string | null }
export interface BotSkills { own: SkillItem[]; library: SkillItem[]; available: { name: string; description: string }[]; builtin: SkillItem[] }
export interface ChangeResult { notice: string; keys?: string[] }

const keyOf = (location: string, name: string) => `${location}/${name}`;
export function splitKey(key: unknown): { location: string; name: string } {
  if (typeof key !== "string" || !key.includes("/")) throw new Error("Choose a skill.");
  const at = key.lastIndexOf("/");
  return { location: key.slice(0, at), name: checkName(key.slice(at + 1)) };
}
const plural = (count: number, one: string, many = `${one}s`) => `${count} ${count === 1 ? one : many}`;

export class SkillsService {
  readonly store: SkillsStore;
  private found: { at: number; sources: FoundSource[]; skills: FoundSkill[] } | null = null;
  constructor(private readonly ctx: CrewFeatureContext, private readonly home?: string) { this.store = new SkillsStore(ctx); }

  private item(place: Place, name: string, stored: Stored, extra: Partial<SkillItem> = {}): SkillItem {
    const writable = place.kind === "library" || place.kind === "chat";
    const meta = writable ? this.store.meta(place, name) : undefined;
    const text = skillText(stored.draft);
    const origin: Origin = place.kind === "builtin" ? "builtin" : place.kind === "found" ? "found" : place.kind === "library" ? (meta?.origin ?? "library") : (meta?.origin ?? "own");
    return { key: keyOf(place.id, name), location: place.id, name, description: stored.draft.description, origin, on: stored.on,
      reviewed: !writable || (meta?.reviewed ?? true), readOnly: !writable, warnings: scanWarnings(text), files: skillFiles(stored.draft).map((file) => file.path),
      ...(meta?.source ? { source: meta.source } : {}), ...(stored.draft.manualOnly ? { manualOnly: true } : {}), ...extra };
  }

  private async builtins(): Promise<SkillItem[]> {
    const place = this.store.place("builtin");
    const summaries = (await this.ctx.app.skills.list(null)).filter((entry) => entry.scope === "builtin");
    return Promise.all(summaries.map(async (entry) => this.item(place, entry.name, { draft: await this.ctx.app.skills.read(null, entry), on: false },
      { description: entry.description })));
  }

  async foundSkills(rescan = false): Promise<{ sources: FoundSource[]; skills: FoundSkill[] }> {
    await this.store.load();
    if (!this.found || rescan || Date.now() - this.found.at > 60_000) {
      const sources = await foundSources(this.store.state.links, this.home);
      const skills = (await Promise.all(sources.map(scanSource))).flat();
      this.found = { at: Date.now(), sources, skills };
    }
    return this.found;
  }

  /** What one bot or channel has: its own skills, the library skills on its list, the rest of the library, built-ins. */
  async botSkills(chat: CrewChat): Promise<BotSkills> {
    await this.store.load();
    const place = this.store.placeOfChat(chat);
    if (place.kind !== "chat") throw new Error("Choose a bot or channel.");
    const own = [...(await this.store.entries(place))].map(([name, stored]) => this.item(place, name, stored));
    const libraryPlace = this.store.writable("library");
    const off = new Set(this.store.state.off[place.conversationId] ?? []);
    const unassigned = new Set(this.store.state.unassigned[place.conversationId] ?? []);
    const library: SkillItem[] = [], available: BotSkills["available"] = [];
    for (const [name, stored] of await this.store.entries(libraryPlace)) {
      if (!stored.on) continue;
      if (unassigned.has(name)) available.push({ name, description: stored.draft.description });
      else library.push(this.item(libraryPlace, name, { ...stored, on: !off.has(name) }));
    }
    return { own: own.sort(byName), library: library.sort(byName), available: available.sort(byName), builtin: await this.builtins() };
  }

  /** Every folder and skill the Finder shows. */
  async snapshot(rescan = false): Promise<Snapshot> {
    await this.store.load();
    const items: SkillItem[] = [];
    const folders: FinderFolder[] = [];
    const places = this.store.places();
    const library = await this.store.entries(places[0]!);
    for (const place of places) {
      const entries = place.kind === "library" ? library : await this.store.entries(place);
      for (const [name, stored] of entries) {
        items.push(this.item(place, name, stored, place.kind !== "library" ? {} : { availability: places.slice(1).flatMap((other) => other.kind !== "chat" ? [] : [{
          location: other.id, label: other.label,
          state: (this.store.state.unassigned[other.conversationId] ?? []).includes(name) ? "unassigned" as const : (this.store.state.off[other.conversationId] ?? []).includes(name) ? "off" as const : "on" as const,
        }]) }));
      }
      folders.push({ location: place.id, label: place.label, group: place.kind === "library" ? "library" : place.chat.kind === "bot" ? "bots" : "channels",
        count: entries.size, readOnly: false, ...(place.kind === "chat" && place.chat.kind === "bot" ? { botId: place.chat.id } : {}) });
    }
    const builtin = await this.builtins();
    items.push(...builtin);
    folders.splice(1, 0, { location: "builtin", label: "Built-in", group: "library", count: builtin.length, readOnly: true });
    const found = await this.foundSkills(rescan);
    for (const source of found.sources) {
      const place = this.store.place(`found:${source.key}`);
      const skills = found.skills.filter((skill) => skill.sourceKey === source.key);
      for (const skill of skills) items.push(this.item(place, skill.draft.name, { draft: skill.draft, on: false }, { source: skill.folder, warnings: skill.warnings, files: skill.files }));
      folders.push({ location: place.id, label: source.label, group: "locations", count: skills.length, readOnly: true, path: source.path, linked: source.linked });
    }
    return { folders, items, undo: this.store.canUndo };
  }

  /** A skill's files and scan warnings, for preview, editing and review. */
  async read(key: unknown): Promise<{ files: SkillFileText[]; warnings: string[]; text: string }> {
    const draft = await this.draftOf(key);
    const text = skillText(draft);
    return { files: skillFiles(draft), warnings: scanWarnings(text), text };
  }

  private async draftOf(key: unknown): Promise<SkillDraft> {
    const { location, name } = splitKey(key);
    const place = this.store.place(location);
    if (place.kind === "builtin") return this.ctx.app.skills.read(null, { scope: "builtin", name });
    if (place.kind === "found") {
      const skill = (await this.foundSkills()).skills.find((entry) => entry.sourceKey === place.sourceKey && entry.draft.name === name);
      if (!skill) throw new Error("This skill is no longer in that folder.");
      return skill.draft;
    }
    return (await this.store.get(place, name)).draft;
  }

  create(location: unknown, input: SkillDraft): Promise<ChangeResult> {
    return this.store.mutate("New skill", async () => {
      const place = this.store.writable(location);
      const draft = checkDraft({ ...input, name: checkName(normalizeName(String(input?.name ?? ""))) });
      if ((await this.store.entries(place)).has(draft.name)) throw new Error(`${place.label} already has a skill named ${draft.name}.`);
      await this.store.put(place, draft.name, { draft, on: true });
      this.store.setMeta(place, draft.name, { reviewed: true, at: Date.now() });
      return { notice: `Created ${draft.name}.`, keys: [keyOf(place.id, draft.name)] };
    });
  }

  /** Saves one file: SKILL.md itself (same name) or a reference file it carries; null text deletes a reference file. */
  saveFile(key: unknown, path: unknown, text: unknown): Promise<ChangeResult> {
    return this.store.mutate("Edit", async () => {
      const { location, name } = splitKey(key);
      const place = this.store.writable(location);
      const stored = await this.store.get(place, name);
      const files = skillFiles(stored.draft);
      if (typeof path !== "string") throw new Error("Choose a file.");
      let main = parseSkillText(files[0]!.text);
      let references = files.slice(1);
      if (path === "SKILL.md") {
        if (typeof text !== "string") throw new Error("SKILL.md cannot be deleted.");
        main = parseSkillText(text);
        if (main.name !== name) throw new Error("Rename the skill instead of changing its name in SKILL.md.");
      } else {
        const clean = checkFilePath(path);
        references = references.filter((file) => file.path !== clean);
        if (typeof text === "string") references.push({ path: clean, text });
        references.sort((a, b) => a.path.localeCompare(b.path));
      }
      await this.store.put(place, name, { draft: joinSkillFiles(main, references), on: stored.on });
      return { notice: text === null ? `Deleted ${path}.` : `Saved ${path}.` };
    });
  }

  rename(key: unknown, newName: unknown): Promise<ChangeResult> {
    return this.store.mutate("Rename", async () => {
      const { location, name } = splitKey(key);
      const place = this.store.writable(location);
      const next = checkName(normalizeName(String(newName ?? "")));
      if (next === name) return { notice: "" };
      if ((await this.store.entries(place)).has(next)) throw new Error(`${place.label} already has a skill named ${next}.`);
      const stored = await this.store.get(place, name);
      await this.store.put(place, next, { draft: { ...stored.draft, name: next }, on: stored.on });
      await this.store.put(place, name, null);
      this.store.setMeta(place, next, this.store.meta(place, name));
      this.store.setMeta(place, name, undefined);
      if (place.kind === "library") this.renameSwitches(name, next);
      return { notice: `Renamed to ${next}.`, keys: [keyOf(place.id, next)] };
    });
  }

  private renameSwitches(from: string, to: string): void {
    for (const map of ["off", "unassigned"] as const) {
      for (const [conversation, names] of Object.entries(this.store.state[map])) {
        if (names.includes(from)) { this.store.setListed(map, conversation, from, false); this.store.setListed(map, conversation, to, true); }
      }
    }
  }

  remove(keys: unknown): Promise<ChangeResult> {
    return this.store.mutate("Remove", async () => {
      const list = this.keys(keys);
      for (const { location, name } of list) {
        const place = this.store.writable(location);
        await this.store.put(place, name, null);
        this.store.setMeta(place, name, undefined);
      }
      return { notice: list.length === 1 ? `Removed ${list[0]!.name}.` : `Removed ${list.length} skills.` };
    });
  }

  /** Copies or moves skills into a place. From a read-only folder it always copies, and the copy waits for review. */
  transfer(keys: unknown, to: unknown, mode: unknown): Promise<ChangeResult> {
    return this.store.mutate(mode === "move" ? "Move" : "Copy", async () => {
      const target = this.store.writable(to);
      const moved: string[] = [];
      const keep: string[] = [];
      for (const { location, name } of this.keys(keys)) {
        const from = this.store.place(location);
        if (from.id === target.id) continue;
        const draft = await this.draftOf(keyOf(location, name));
        const sameName = (await this.store.entries(target)).get(name);
        if (sameName) {
          if (skillText(sameName.draft) === skillText(draft)) { moved.push(name); continue; }
          throw new Error(`${target.label} already has a different skill named ${name}. Rename one first.`);
        }
        const outside = from.kind === "found";
        const writable = from.kind === "library" || from.kind === "chat";
        const meta = writable ? this.store.meta(from, name) : undefined;
        const on = outside ? false : writable ? (await this.store.get(from, name)).on : true;
        await this.store.put(target, name, { draft, on });
        this.store.setMeta(target, name, outside ? { origin: "imported", reviewed: false, source: from.label, at: Date.now() } : meta);
        if (mode === "move" && writable) {
          await this.store.put(from, name, null);
          this.store.setMeta(from, name, undefined);
        }
        if (target.kind === "library") keep.push(...await this.ownCopies(name));
        moved.push(name);
      }
      const verb = mode === "move" ? "Moved" : "Copied";
      const note = keep.length ? ` These keep their own copy: ${[...new Set(keep)].join(", ")}.` : "";
      return { notice: `${verb} ${moved.length === 1 ? moved[0] : plural(moved.length, "skill")} to ${target.label}.${note}`, keys: moved.map((name) => keyOf(target.id, name)) };
    });
  }

  private async ownCopies(name: string): Promise<string[]> {
    const names: string[] = [];
    for (const place of this.store.places().slice(1)) if ((await this.store.entries(place)).has(name)) names.push(place.label);
    return names;
  }

  duplicate(key: unknown): Promise<ChangeResult> {
    return this.store.mutate("Duplicate", async () => {
      const { location, name } = splitKey(key);
      const place = this.store.writable(location);
      const stored = await this.store.get(place, name);
      const copy = await this.store.freeName(place, name);
      await this.store.put(place, copy, { draft: { ...stored.draft, name: copy }, on: stored.on });
      this.store.setMeta(place, copy, this.store.meta(place, name));
      return { notice: `Duplicated as ${copy}.`, keys: [keyOf(place.id, copy)] };
    });
  }

  /**
   * Switches a skill. `forLocation` set on a library skill switches it for that bot or channel only.
   * An unreviewed skill turns on only with `reviewed`, which the review dialog sends.
   */
  setOn(key: unknown, on: unknown, options: { forLocation?: unknown; reviewed?: unknown } = {}): Promise<ChangeResult> {
    return this.store.mutate(on ? "Turn on" : "Turn off", async () => {
      const { location, name } = splitKey(key);
      const place = this.store.writable(location);
      const stored = await this.store.get(place, name);
      if (options.forLocation !== undefined && place.kind === "library") {
        const target = this.store.writable(options.forLocation);
        if (target.kind !== "chat") throw new Error("Choose a bot.");
        this.store.setListed("off", target.conversationId, name, on !== true);
        this.store.setListed("unassigned", target.conversationId, name, false);
        return { notice: `${on ? "Turned on" : "Turned off"} ${name} for ${target.label}.` };
      }
      const meta = this.store.meta(place, name);
      if (on === true && meta && !meta.reviewed && options.reviewed !== true) throw new Error(`Review ${name} before enabling it.`);
      await this.store.put(place, name, { draft: stored.draft, on: on === true });
      if (on === true && meta) this.store.setMeta(place, name, { ...meta, reviewed: true });
      return { notice: `${on ? "Turned on" : "Turned off"} ${name}.` };
    });
  }

  /** Adds a library skill back to a bot's list, or takes it off (the skill stays in the library). */
  assign(location: unknown, name: unknown, assigned: unknown): Promise<ChangeResult> {
    return this.store.mutate(assigned ? "Assign" : "Unassign", async () => {
      const target = this.store.writable(location);
      if (target.kind !== "chat") throw new Error("Choose a bot.");
      const skill = checkName(name);
      await this.store.get(this.store.writable("library"), skill);
      this.store.setListed("unassigned", target.conversationId, skill, assigned !== true);
      this.store.setListed("off", target.conversationId, skill, false);
      return { notice: assigned ? `Added ${skill} to ${target.label}.` : `Took ${skill} off ${target.label}'s list. It stays in the library.` };
    });
  }

  /** Puts a bot's own skill in the library, so every bot (and every bot added later) has it. */
  async useOnAllBots(key: unknown): Promise<ChangeResult> {
    const { location } = splitKey(key);
    if (this.store.place(location).kind !== "chat") throw new Error("This skill is already on every bot.");
    return this.transfer([key], "library", "move");
  }

  /** Pasted SKILL.md text: lands off, waiting for review. Links are not fetched. */
  importText(location: unknown, text: unknown): Promise<ChangeResult> {
    if (typeof text !== "string" || !text.trim()) return Promise.reject(new Error("Paste the text of a SKILL.md."));
    const trimmed = text.trim();
    if (/^(?:https?:\/\/|npx\s|[\w.-]+\/[\w.-]+$)/i.test(trimmed)) {
      return Promise.reject(new Error("Links are not fetched: everything stays on this computer. Paste the SKILL.md text, or import its folder."));
    }
    return this.importFiles(location, [{ path: "SKILL.md", text: trimmed }], "Pasted");
  }

  async importFolder(location: unknown): Promise<ChangeResult | null> {
    this.store.writable(location);
    const [folder] = await this.ctx.app.pickFiles({ title: "Import a skill folder", folders: true });
    if (!folder) return null;
    const { files, leftOut } = await readFolder(folder);
    return this.importFiles(location, files, folder, leftOut);
  }

  /** Files from the computer (a folder, dropped files): every skill in them lands off, waiting for review. */
  importFiles(location: unknown, input: unknown, source = "Dropped files", earlier: ImportResult["leftOut"] = []): Promise<ChangeResult> {
    const files = checkIncoming(input);
    return this.store.mutate("Import", async () => {
      const place = this.store.writable(location);
      const result = splitIntoSkills(files, source);
      const added: string[] = [];
      for (const skill of result.skills) {
        const name = await this.store.freeName(place, skill.draft.name);
        await this.store.put(place, name, { draft: { ...skill.draft, name }, on: false });
        this.store.setMeta(place, name, { origin: "imported", reviewed: false, source, at: Date.now() });
        added.push(name);
      }
      if (!added.length) throw new Error(result.problems[0] ?? "No SKILL.md found. A skill is a folder with a SKILL.md, or a Markdown file with name and description frontmatter.");
      const left = describeLeftOut([...earlier, ...result.leftOut]);
      const head = added.length === 1 ? `Imported ${added[0]}, off until you review it.` : `Imported ${plural(added.length, "skill")}, off until you review them.`;
      return { notice: [head, left, result.problems.length ? `Not imported: ${result.problems.slice(0, 3).join("; ")}.` : ""].filter(Boolean).join(" "), keys: added.map((name) => keyOf(place.id, name)) };
    });
  }

  async link(path?: unknown): Promise<ChangeResult | null> {
    const folder = typeof path === "string" && path.trim() ? path.trim() : (await this.ctx.app.pickFiles({ title: "Link a skills folder", folders: true }))[0];
    if (!folder) return null;
    await readFolder(folder);
    return this.store.mutate("Link folder", async () => {
      if (!this.store.state.links.includes(folder)) this.store.state.links = [...this.store.state.links, folder];
      this.found = null;
      return { notice: `Linked ${folder.split("/").at(-1) || folder}.` };
    });
  }

  unlink(location: unknown): Promise<ChangeResult> {
    return this.store.mutate("Unlink folder", async () => {
      const place = this.store.place(location);
      const source = place.kind === "found" ? (await this.foundSkills()).sources.find((entry) => entry.key === place.sourceKey && entry.linked) : undefined;
      if (!source) throw new Error("Only a linked folder can be unlinked.");
      this.store.state.links = this.store.state.links.filter((entry) => entry !== source.path);
      this.found = null;
      return { notice: `Unlinked ${source.label}.` };
    });
  }

  async undo(): Promise<ChangeResult> {
    const label = await this.store.undo();
    this.found = null;
    return { notice: label ? `Undid ${label.toLowerCase()}.` : "Nothing to undo." };
  }

  private keys(input: unknown): { location: string; name: string }[] {
    if (!Array.isArray(input) || !input.length || input.length > 200) throw new Error("Choose up to 200 skills.");
    return input.map(splitKey);
  }
}

const byName = (a: { name: string }, b: { name: string }) => a.name.localeCompare(b.name);

function checkIncoming(input: unknown): IncomingFile[] {
  if (!Array.isArray(input) || !input.length || input.length > 400) throw new Error("Add between 1 and 400 files.");
  let total = 0;
  return input.map((file) => {
    const { path, text, executable } = (file ?? {}) as Record<string, unknown>;
    if (typeof path !== "string" || !path || path.length > 512) throw new Error("A dropped file has no usable name.");
    if (text !== null && typeof text !== "string") throw new Error("Dropped files arrive as text.");
    total += typeof text === "string" ? text.length : 0;
    if (total > 16 * 1024 * 1024) throw new Error("Drop at most 16 MB at a time.");
    return { path, text, executable: executable === true };
  });
}
