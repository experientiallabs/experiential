import { createHash } from "node:crypto";
import type { CrewChat, SkillDraft } from "../../shared.js";
import { foundSources, projectSkills, scanSource, type FoundSkill, type FoundSource } from "./skills-found.js";
import { readFolder } from "./skills-import.js";
import { SkillsImporter } from "./skills-importer.js";
import { SkillsStore, type Meta, type Origin, type Place, type Stored, type Usage } from "./skills-store.js";
import { checkDraft, checkFilePath, checkName, joinSkillFiles, normalizeName, parseSkillText, scanWarnings, skillFiles, skillText, type SkillFileText } from "./skills-text.js";
import type { CrewFeatureContext } from "./types.js";
import { botOfConversation, departmentsOf, readGrants, renameGrant } from "./skills-departments.js";
import { skillWords } from "../../skill-title.js";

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
  /** sha256 of the SKILL.md text the person saw; a rename or edit sends it back so a stale view cannot overwrite a newer skill. */
  sha: string;
  /** "name version" of the plugin it came with. */
  plugin?: string;
  usage?: Usage;
  /** When it was imported, and the facts its SKILL.md frontmatter carried (version, license, compatibility, tags). */
  importedAt?: number;
  version?: string;
  license?: string;
  compatibility?: string;
  tags?: string[];
  /** A rule of the person's: its whole text goes into every run of its bot, to follow exactly. */
  personRules?: boolean;
  /** A library skill this bot has because its department was granted it: the department's name. */
  department?: string;
  /** For a library skill: each bot's and channel's state. */
  availability?: { location: string; label: string; state: "on" | "off" | "unassigned" }[];
}
export interface FinderFolder { location: string; label: string; group: "library" | "bots" | "channels" | "locations"; count: number; readOnly: boolean; path?: string; linked?: boolean; botId?: string; missing?: boolean }
export interface Snapshot {
  folders: FinderFolder[]; items: SkillItem[]; undo: string | null;
  /** Department id -> the library skills it grants (see skills-departments.ts). */
  grants: Record<string, string[]>;
}
export interface BotSkills {
  own: SkillItem[]; library: SkillItem[]; available: { name: string; description: string }[]; builtin: SkillItem[];
  /** Skills its project folder carries, read only (a private folder has none). */
  project: SkillItem[];
}
export interface ChangeResult {
  notice: string; keys?: string[];
  /** A learned skill was enabled and the setting asks first: offer to share it with this department. */
  shareOffer?: { key: string; departmentId: string; departmentName: string };
}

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
  /** The last read of each project folder's skills, by its found key. */
  private readonly projects = new Map<string, FoundSkill[]>();
  readonly importer: SkillsImporter;
  constructor(readonly ctx: CrewFeatureContext, private readonly home?: string) { this.store = new SkillsStore(ctx); this.importer = new SkillsImporter(this); }

  private item(place: Place, name: string, stored: Stored, extra: Partial<SkillItem> = {}): SkillItem {
    const writable = place.kind === "library" || place.kind === "chat";
    const meta = writable ? this.store.meta(place, name) : undefined;
    const text = skillText(stored.draft);
    const origin: Origin = place.kind === "builtin" ? "builtin" : place.kind === "found" ? "found" : place.kind === "library" ? (meta?.origin ?? "library") : (meta?.origin ?? "own");
    return { key: keyOf(place.id, name), location: place.id, name, description: stored.draft.description, origin, on: stored.on,
      reviewed: !writable || (meta?.reviewed ?? true), readOnly: !writable, warnings: scanWarnings(text), files: skillFiles(stored.draft).map((file) => file.path),
      sha: shaOf(text), ...(meta?.plugin ? { plugin: meta.plugin } : {}), ...(this.store.state.usage[name] && place.kind !== "found" ? { usage: this.store.state.usage[name] } : {}),
      ...(meta?.source ? { source: meta.source } : {}), ...(stored.draft.manualOnly ? { manualOnly: true } : {}), ...factsOf(meta), ...extra };
  }

  private async builtins(): Promise<SkillItem[]> {
    const place = this.store.place("builtin");
    const summaries = (await this.ctx.app.skillLibrary.list(null)).filter((entry) => entry.scope === "builtin");
    return Promise.all(summaries.map(async (entry) => this.item(place, entry.name, { draft: await this.ctx.app.skillLibrary.read(null, entry), on: false },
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
    // A bot's list counts its own uses; a channel's counts every bot's.
    const usage = (name: string) => chat.kind === "bot" ? this.store.state.botUsage[chat.id]?.[name] : this.store.state.usage[name];
    const used = (item: SkillItem): SkillItem => { const { usage: _all, ...rest } = item; const mine = usage(item.name); return mine ? { ...rest, usage: mine } : rest; };
    const own = [...(await this.store.entries(place))].map(([name, stored]) => used(this.item(place, name, stored)));
    const libraryPlace = this.store.writable("library");
    const off = new Set(this.store.state.off[place.conversationId] ?? []);
    const unassigned = new Set(this.store.state.unassigned[place.conversationId] ?? []);
    // A department grant puts a skill on its bots' lists; a bot that took it off keeps it off.
    const { hidden, granted, department } = await this.grantView(place.conversationId);
    const library: SkillItem[] = [], available: BotSkills["available"] = [];
    for (const [name, stored] of await this.store.entries(libraryPlace)) {
      if (!stored.on || hidden.has(name)) continue;
      if (unassigned.has(name)) available.push({ name, description: stored.draft.description });
      else library.push(used(this.item(libraryPlace, name, { ...stored, on: !off.has(name) }, granted.has(name) && department ? { department } : {})));
    }
    return { own: own.sort(byName), library: library.sort(byName), available: available.sort(byName), builtin: await this.builtins(), project: await this.projectItems(place.conversationId) };
  }

  /** The read-only skills a conversation's project folder carries. */
  private async projectItems(conversationId: string): Promise<SkillItem[]> {
    const workspace = await this.ctx.workspace(conversationId).catch(() => null);
    if (!workspace || workspace.private) return [];
    const skills = await projectSkills(workspace.path).catch(() => []);
    if (!skills[0]) return [];
    this.projects.set(skills[0].sourceKey, skills);
    const place: Place = { kind: "found", id: `found:${skills[0].sourceKey}`, label: workspace.path.split(/[\\/]/).at(-1) || workspace.path, sourceKey: skills[0].sourceKey };
    return skills.map((skill) => this.item(place, skill.draft.name, { draft: skill.draft, on: false }, { source: skill.folder, warnings: skill.warnings, files: skill.files, origin: "project" })).sort(byName);
  }

  /**
   * What department grants do to one conversation's library: skills scoped to other departments
   * (hidden) and skills its bot's department grants (on its list unless the bot took it off).
   */
  async grantView(conversationId: string): Promise<{ hidden: Set<string>; granted: Set<string>; department?: string }> {
    const grants = await readGrants(this.ctx);
    const departments = await departmentsOf(this.ctx);
    const botId = botOfConversation(this.ctx.roster(), conversationId);
    const known = new Set(departments.map((entry) => entry.id));
    const home = botId ? departments.find((entry) => entry.botIds.includes(botId)) : undefined;
    const mine = home?.id;
    const granted = new Set(mine ? grants[mine] ?? [] : []);
    const hidden = new Set<string>();
    for (const [id, names] of Object.entries(grants)) if (known.has(id)) for (const name of names) if (!granted.has(name)) hidden.add(name);
    for (const name of this.store.state.deferred[conversationId] ?? []) hidden.add(name);
    return { hidden, granted, ...(home ? { department: home.name } : {}) };
  }

  /** Every folder and skill the Finder shows. */
  async snapshot(rescan = false): Promise<Snapshot> {
    await this.store.load();
    const items: SkillItem[] = [];
    const folders: FinderFolder[] = [];
    const places = this.store.places();
    const library = await this.store.entries(places[0]!);
    // Department grants decide which departments' bots have a granted library skill; a bot's own off or take-off still wins.
    const views = new Map(await Promise.all(places.flatMap((place) => place.kind === "chat" ? [this.grantView(place.conversationId).then((view) => [place.id, view] as const)] : [])));
    const stateFor = (other: Extract<Place, { kind: "chat" }>, name: string): "on" | "off" | "unassigned" => {
      const view = views.get(other.id);
      if (view?.hidden.has(name)) return "unassigned";
      if ((this.store.state.off[other.conversationId] ?? []).includes(name)) return "off";
      if ((this.store.state.unassigned[other.conversationId] ?? []).includes(name)) return "unassigned";
      return "on";
    };
    for (const place of places) {
      const entries = place.kind === "library" ? library : await this.store.entries(place);
      for (const [name, stored] of entries) {
        items.push(this.item(place, name, stored, place.kind !== "library" ? {} : { availability: places.slice(1).flatMap((other) => other.kind !== "chat" ? [] : [{
          location: other.id, label: other.label, state: stateFor(other, name),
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
      folders.push({ location: place.id, label: source.label, group: "locations", count: skills.length, readOnly: true, path: source.path, linked: source.linked, ...(source.missing ? { missing: true } : {}) });
    }
    return { folders, items, undo: this.store.canUndo, grants: await readGrants(this.ctx) };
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
    if (place.kind === "builtin") return this.ctx.app.skillLibrary.read(null, { scope: "builtin", name });
    if (place.kind === "found") {
      const skill = [...(await this.foundSkills()).skills, ...this.projects.get(place.sourceKey) ?? []].find((entry) => entry.sourceKey === place.sourceKey && entry.draft.name === name);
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
  saveFile(key: unknown, path: unknown, text: unknown, sha?: unknown): Promise<ChangeResult> {
    return this.store.mutate("Edit", async () => {
      const { location, name } = splitKey(key);
      const place = this.store.writable(location);
      const stored = await this.store.get(place, name);
      checkSha(stored, sha);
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

  rename(key: unknown, newName: unknown, sha?: unknown): Promise<ChangeResult> {
    return this.store.mutate("Rename", async () => {
      const { location, name } = splitKey(key);
      const place = this.store.writable(location);
      const next = checkName(normalizeName(String(newName ?? "")));
      if (next === name) return { notice: "" };
      if ((await this.store.entries(place)).has(next)) throw new Error(`${place.label} already has a skill named ${next}.`);
      const stored = await this.store.get(place, name);
      checkSha(stored, sha);
      await this.store.put(place, next, { draft: { ...stored.draft, name: next }, on: stored.on });
      await this.store.put(place, name, null);
      this.store.setMeta(place, next, this.store.meta(place, name));
      this.store.setMeta(place, name, undefined);
      if (place.kind === "library") { this.renameSwitches(name, next); await renameGrant(this.ctx, name, next); }
      return { notice: `Renamed to ${next}.`, keys: [keyOf(place.id, next)] };
    });
  }

  private renameSwitches(from: string, to: string): void {
    for (const map of ["off", "unassigned", "leadOff"] as const) {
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
      return { notice: `${verb} ${moved.length === 1 ? skillWords(moved[0]!) : plural(moved.length, "skill")} to ${target.label}.${note}`, keys: moved.map((name) => keyOf(target.id, name)) };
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
        // The person's switch replaces a lead's: from now on this Off (or On) is theirs.
        this.store.setListed("leadOff", target.conversationId, name, false);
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
      this.store.setListed("leadOff", target.conversationId, skill, false);
      return { notice: assigned ? `Added ${skill} to ${target.label}.` : `Took ${skill} off ${target.label}'s list. It stays in the library.` };
    });
  }

  /**
   * Adds library skills to several bots' lists at once, or takes them off, as one change (one Undo).
   * Every name must be a library skill; an unknown one refuses the whole change.
   */
  assignMany(locations: unknown, names: unknown, assigned: unknown): Promise<ChangeResult> {
    return this.store.mutate(assigned ? "Assign" : "Unassign", async () => {
      if (!Array.isArray(locations) || !locations.length || locations.length > 200) throw new Error("Choose up to 200 bots.");
      if (!Array.isArray(names) || !names.length || names.length > 200) throw new Error("Choose up to 200 skills.");
      const skills = [...new Set(names.map(checkName))];
      const library = await this.store.entries(this.store.writable("library"));
      const unknown = skills.filter((name) => !library.has(name));
      if (unknown.length) throw new Error(`The library has no skill named ${unknown.join(", ")}.`);
      const targets = locations.map((location) => this.store.writable(location));
      if (targets.some((target) => target.kind !== "chat")) throw new Error("Choose bots or channels.");
      for (const target of targets as Extract<Place, { kind: "chat" }>[]) for (const skill of skills) {
        this.store.setListed("unassigned", target.conversationId, skill, assigned !== true);
        this.store.setListed("off", target.conversationId, skill, false);
        this.store.setListed("leadOff", target.conversationId, skill, false);
      }
      const what = skills.length === 1 ? skillWords(skills[0]!) : plural(skills.length, "skill");
      const who = targets.length === 1 ? targets[0]!.label : plural(targets.length, "bot");
      return { notice: assigned ? `Added ${what} to ${who}.` : `Took ${what} off ${who}. ${skills.length === 1 ? "It stays" : "They stay"} in the library.` };
    });
  }

  /**
   * A channel's lead switches a library skill for teammates (`skill_teammates`). The person's own Off
   * wins: a lead turns back on only what a lead turned off.
   */
  leadSwitch(name: string, conversationIds: readonly string[], on: boolean): Promise<string> {
    return this.store.mutate(on ? "Lead turned on" : "Lead turned off", async () => {
      const skill = checkName(normalizeName(name));
      const stored = (await this.store.entries(this.store.writable("library"))).get(skill);
      if (!stored?.on) throw new Error(`The shared library has no skill named ${skill} that is on.`);
      const changed: string[] = [], kept: string[] = [];
      for (const conversationId of conversationIds) {
        const label = this.store.places().find((place) => place.kind === "chat" && place.conversationId === conversationId)?.label ?? conversationId;
        const off = (this.store.state.off[conversationId] ?? []).includes(skill);
        const byLead = (this.store.state.leadOff[conversationId] ?? []).includes(skill);
        if ((this.store.state.unassigned[conversationId] ?? []).includes(skill) || (on && off && !byLead)) { kept.push(label); continue; }
        if (on === !off) { changed.push(label); continue; }
        this.store.setListed("off", conversationId, skill, !on);
        this.store.setListed("leadOff", conversationId, skill, !on);
        changed.push(label);
      }
      const done = changed.length ? `Turned ${skill} ${on ? "on" : "off"} for ${changed.join(", ")}.` : "";
      const refused = kept.length ? `Left ${kept.join(", ")} as the person set it; ask the person to change that.` : "";
      return [done, refused].filter(Boolean).join(" ");
    });
  }

  /** Puts a bot's own skill in the library, so every bot (and every bot added later) has it. */
  async useOnAllBots(key: unknown): Promise<ChangeResult> {
    const { location } = splitKey(key);
    if (this.store.place(location).kind !== "chat") throw new Error("This skill is already on every bot.");
    return this.transfer([key], "library", "move");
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

/** A skill's import date and frontmatter facts, as its item shows them. */
function factsOf(meta: Meta | undefined): Partial<SkillItem> {
  if (!meta) return {};
  return { ...(meta.origin === "imported" ? { importedAt: meta.at } : {}), ...(meta.version ? { version: meta.version } : {}), ...(meta.license ? { license: meta.license } : {}),
    ...(meta.compatibility ? { compatibility: meta.compatibility } : {}), ...(meta.tags?.length ? { tags: meta.tags } : {}), ...(meta.personRules ? { personRules: true } : {}) };
}

export const shaOf = (text: string) => createHash("sha256").update(text).digest("hex");
/** A rename or edit from a view of the skill that is no longer current is refused, never applied over the newer text. */
function checkSha(stored: Stored, sha: unknown): void {
  if (sha === undefined) return;
  if (typeof sha !== "string" || !/^[0-9a-f]{64}$/.test(sha)) throw new Error("This change carries no valid version of the skill.");
  if (shaOf(skillText(stored.draft)) !== sha) throw new Error("This skill changed since it was read. Look at it again, then try once more.");
}

const byName = (a: { name: string }, b: { name: string }) => a.name.localeCompare(b.name);
