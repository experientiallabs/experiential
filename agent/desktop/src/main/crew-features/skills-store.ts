import { readdir, rm } from "node:fs/promises";
import { join } from "node:path";
import type { CrewChat, SkillDraft } from "../../shared.js";
import { readSkillFile } from "../skills.js";
import { writeTextAtomic } from "./knowledge-io.js";
import { checkDraft, checkName, SKILL_NAME, skillText } from "./skills-text.js";
import type { CrewFeatureContext } from "./types.js";

/**
 * Where Crew's skills live and how they move. A place is the shared library (the app scope: every
 * bot), a bot's or channel's own skills (its conversation's chat scope), the bundled skills, or a
 * read-only folder on this computer. Each skill of a writable place is ON (in the app's library, so
 * runs load it) or OFF (kept in this feature's folder, so no run sees it). A library skill can also
 * be off or unassigned for one bot only: the app's run filter leaves it out of that bot's runs.
 */

export type PlaceId = string;
export type Place =
  | { kind: "library"; id: "library"; label: string }
  | { kind: "builtin"; id: "builtin"; label: string }
  | { kind: "chat"; id: PlaceId; label: string; chat: CrewChat; conversationId: string }
  | { kind: "found"; id: PlaceId; label: string; sourceKey: string };
export type Origin = "own" | "learned" | "imported" | "library" | "builtin" | "found" | "project";

/** Facts a skill's SKILL.md frontmatter carries beyond its name and description, kept from its import. */
export interface SkillFacts { version?: string; license?: string; compatibility?: string; tags?: string[] }
export interface Meta extends SkillFacts {
  origin?: "learned" | "imported"; reviewed: boolean; source?: string; at: number; plugin?: string;
  /** The person's own rule, written down by a bot: its whole text goes into every run before the skill list, to follow exactly. */
  personRules?: boolean;
}
export interface Usage { count: number; lastAt: number; lastBotId?: string }
export const TEAMMATE_SKILLS = ["yes", "ask", "no"] as const;
export type TeammateSkills = typeof TEAMMATE_SKILLS[number];
export interface SkillsState {
  version: 1;
  /** Library skills switched off for one conversation, and ones taken off its list. */
  off: Record<string, string[]>;
  unassigned: Record<string, string[]>;
  /** Of `off`, the ones a channel's lead turned off (the rest are the person's, which a lead never turns back on). */
  leadOff: Record<string, string[]>;
  /** Per slot ("library" or a conversation id), per skill name. */
  meta: Record<string, Record<string, Meta>>;
  links: string[];
  proposalsAllowed: boolean;
  /** Automatic learning: off by default; a review after this many tool steps. */
  learnAutomatically: boolean;
  reviewSteps: number;
  /** Per conversation: tool steps since the last review, and when it ran. */
  learn: Record<string, { steps: number; lastAt: number }>;
  learnDaily: { day: string; count: number };
  /** Uses per skill name: launches and reads of its file. */
  usage: Record<string, Usage>;
  /** The same uses per bot (bot id, then skill name), so a bot's own list says what it used. */
  botUsage: Record<string, Record<string, Usage>>;
  /** A bot's learned skill, once enabled: kept to the bot, offered to its department, or shared at once. */
  shareLearned: "off" | "ask" | "auto";
  /** Whether a channel's lead may change its teammates' skills: at once, as a proposal the person reviews, or never. */
  teammateSkills: TeammateSkills;
  /**
   * Per conversation: shared skills left out of its skill list, so a running conversation keeps its
   * prompt (and cache); `shareNotes` are the ones it is told about once instead.
   */
  deferred: Record<string, string[]>;
  shareNotes: Record<string, string[]>;
}
export const EMPTY_STATE: SkillsState = { version: 1, off: {}, unassigned: {}, leadOff: {}, meta: {}, links: [], proposalsAllowed: true,
  learnAutomatically: false, reviewSteps: 10, learn: {}, learnDaily: { day: "", count: 0 }, usage: {}, botUsage: {}, shareLearned: "off", teammateSkills: "ask", deferred: {}, shareNotes: {} };

export interface Stored { draft: SkillDraft; on: boolean }
type Writable = Extract<Place, { kind: "library" | "chat" }>;
interface Touched { place: Writable; name: string; before: Stored | null }
interface Change { label: string; touched: Touched[]; state: SkillsState }

const UNDO_DEPTH = 20;
const slotKey = (place: Writable) => place.kind === "library" ? "library" : place.conversationId;

export class SkillsStore {
  private queue: Promise<unknown> = Promise.resolve();
  private change: Change | null = null;
  private readonly history: Change[] = [];
  state: SkillsState = structuredClone(EMPTY_STATE);
  private loaded = false;

  constructor(private readonly ctx: CrewFeatureContext) {}

  async load(): Promise<SkillsState> {
    if (!this.loaded) {
      const saved = await this.ctx.readJson<Partial<SkillsState>>("state.json", EMPTY_STATE);
      this.state = { ...structuredClone(EMPTY_STATE), ...saved, version: 1 };
      this.loaded = true;
    }
    return this.state;
  }
  saveState(): Promise<void> { return this.ctx.writeJson("state.json", this.state); }

  /** Runs one change at a time; `label` names it for Undo. */
  mutate<T>(label: string, action: () => Promise<T>): Promise<T> {
    const next = this.queue.then(async () => {
      await this.load();
      this.change = { label, touched: [], state: structuredClone(this.state) };
      try {
        const result = await action();
        await this.saveState();
        const switches = (state: SkillsState) => JSON.stringify([state.off, state.unassigned, state.leadOff, state.meta, state.links]);
        if (this.change.touched.length || switches(this.change.state) !== switches(this.state)) {
          this.history.push(this.change);
          if (this.history.length > UNDO_DEPTH) this.history.shift();
        }
        return result;
      } finally { this.change = null; }
    });
    this.queue = next.catch(() => {});
    return next;
  }

  /** Puts back what the last change replaced. */
  undo(): Promise<string | null> {
    const next = this.queue.then(async () => {
      const last = this.history.pop();
      if (!last) return null;
      for (const entry of [...last.touched].reverse()) await this.writeSlot(entry.place, entry.name, entry.before);
      // Settings and counters keep their current values; only the skills' own switches go back.
      this.state = { ...this.state, off: last.state.off, unassigned: last.state.unassigned, leadOff: last.state.leadOff, meta: last.state.meta, links: last.state.links };
      await this.saveState();
      return last.label;
    });
    this.queue = next.catch(() => {});
    return next;
  }
  get canUndo(): string | null { return this.history.at(-1)?.label ?? null; }

  place(id: unknown): Place {
    if (id === "library") return { kind: "library", id, label: "Library" };
    if (id === "builtin") return { kind: "builtin", id, label: "Built-in" };
    if (typeof id === "string" && id.startsWith("found:")) return { kind: "found", id, label: "This computer", sourceKey: id.slice(6) };
    const match = typeof id === "string" ? /^(bot|channel):([0-9a-f-]{36})$/.exec(id) : null;
    if (match) {
      const roster = this.ctx.roster();
      const record = match[1] === "bot" ? roster.bots.find((bot) => bot.id === match[2]) : roster.channels.find((channel) => channel.id === match[2]);
      if (record) return { kind: "chat", id: id as string, label: record.name, chat: { kind: match[1] as "bot" | "channel", id: record.id }, conversationId: record.conversationId };
    }
    throw new Error("That bot or folder no longer exists.");
  }
  writable(id: unknown): Writable {
    const place = this.place(id);
    if (place.kind !== "library" && place.kind !== "chat") throw new Error("This folder is read-only. Copy the skill into the library to change it.");
    return place;
  }
  placeOfChat(chat: CrewChat): Writable { return this.writable(`${chat.kind}:${chat.id}`); }
  /** Every writable place: the library, then each bot, then each channel. */
  places(): Writable[] {
    const roster = this.ctx.roster();
    return [this.writable("library"), ...roster.bots.map((bot) => this.writable(`bot:${bot.id}`)), ...roster.channels.map((channel) => this.writable(`channel:${channel.id}`))];
  }

  private offDir(place: Writable): string { return join(this.ctx.dataDir, "off", slotKey(place)); }
  private scope(place: Writable) { return place.kind === "library" ? { id: null, scope: "app" as const } : { id: place.conversationId, scope: "chat" as const }; }

  /** The skills of a writable place, on and off, by name. */
  async entries(place: Writable): Promise<Map<string, Stored>> {
    const { id, scope } = this.scope(place);
    const result = new Map<string, Stored>();
    for (const summary of (await this.ctx.app.skillLibrary.list(id)).filter((entry) => entry.scope === scope)) {
      try { result.set(summary.name, { draft: await this.ctx.app.skillLibrary.read(id, { scope, name: summary.name }), on: true }); } catch { /* removed meanwhile */ }
    }
    const files = await readdir(this.offDir(place)).catch(() => [] as string[]);
    for (const file of files) {
      const name = file.slice(0, -3);
      if (!file.endsWith(".md") || !SKILL_NAME.test(name) || result.has(name)) continue;
      try { result.set(name, { draft: await readSkillFile(join(this.offDir(place), file)), on: false }); } catch { /* unreadable: left out */ }
    }
    return result;
  }
  /** Where a stored skill's file is: the app's skill file while on, its copy in the off folder while off. */
  async pathOf(place: Writable, name: string): Promise<string> {
    const { id, scope } = this.scope(place);
    const on = (await this.ctx.app.skillLibrary.list(id)).some((entry) => entry.scope === scope && entry.name === name);
    return on ? this.ctx.app.skillLibrary.pathOf(id, { scope, name }) : join(this.offDir(place), `${checkName(name)}.md`);
  }
  async get(place: Writable, name: string): Promise<Stored> {
    const found = (await this.entries(place)).get(checkName(name));
    if (!found) throw new Error("This skill no longer exists.");
    return found;
  }

  meta(place: Writable, name: string): Meta | undefined { return this.state.meta[slotKey(place)]?.[name]; }
  setMeta(place: Writable, name: string, meta: Meta | undefined): void {
    const key = slotKey(place);
    const slot = { ...this.state.meta[key] };
    if (meta) slot[name] = meta; else delete slot[name];
    this.state.meta = { ...this.state.meta, [key]: slot };
  }

  /** Writes a skill on or off (or removes it with null), remembering what was there for Undo. */
  async put(place: Writable, name: string, value: Stored | null): Promise<void> {
    if (!this.change) throw new Error("Skill changes run through mutate().");
    if (!this.change.touched.some((entry) => entry.place.id === place.id && entry.name === name)) {
      this.change.touched.push({ place, name, before: (await this.entries(place)).get(name) ?? null });
    }
    await this.writeSlot(place, name, value && { draft: checkDraft({ ...value.draft, name }), on: value.on });
  }

  private async writeSlot(place: Writable, name: string, value: Stored | null): Promise<void> {
    const { id, scope } = this.scope(place);
    const isOn = (await this.ctx.app.skillLibrary.list(id)).some((entry) => entry.scope === scope && entry.name === name);
    const offPath = join(this.offDir(place), `${name}.md`);
    if (value?.on) await this.ctx.app.skillLibrary.save(id, scope, value.draft, !isOn);
    else if (isOn) await this.ctx.app.skillLibrary.remove(id, { scope, name });
    if (value && !value.on) await writeTextAtomic(offPath, skillText(value.draft));
    else await rm(offPath, { force: true });
  }

  /** A name not yet used in the place: `name`, `name-2`, `name-3`... */
  async freeName(place: Writable, name: string): Promise<string> {
    const taken = await this.entries(place);
    if (!taken.has(name)) return name;
    const base = name.replace(/-\d+$/, "").slice(0, 60);
    for (let index = 2; ; index++) if (!taken.has(`${base}-${index}`)) return `${base}-${index}`;
  }

  /** Library skills one conversation's runs leave out: switched off there or taken off its list. */
  excludedFor(conversationId: string): Set<string> {
    return new Set([...this.state.off[conversationId] ?? [], ...this.state.unassigned[conversationId] ?? []]);
  }
  setListed(map: "off" | "unassigned" | "leadOff" | "deferred" | "shareNotes", conversationId: string, name: string, present: boolean): void {
    const names = new Set(this.state[map][conversationId] ?? []);
    if (present) names.add(name); else names.delete(name);
    this.state[map] = { ...this.state[map], [conversationId]: [...names].sort() };
  }

  /** Saves state outside the undo history (settings, counters), in the same queue as changes. */
  update(action: (state: SkillsState) => void): Promise<void> {
    const next = this.queue.then(async () => { await this.load(); action(this.state); await this.saveState(); });
    this.queue = next.catch(() => {});
    return next;
  }

  /** Forgets a removed bot's or channel's off skills and switches. */
  async forget(conversationId: string): Promise<void> {
    await this.load();
    await rm(join(this.ctx.dataDir, "off", conversationId), { recursive: true, force: true });
    for (const map of ["off", "unassigned", "leadOff", "meta", "learn", "deferred", "shareNotes"] as const) { const copy = { ...this.state[map] }; delete copy[conversationId]; this.state[map] = copy as never; }
    await this.saveState();
  }
}
