import { createHash } from "node:crypto";
import { lstat, opendir } from "node:fs/promises";
import { join } from "node:path";
import { crewColors, type CrewColor, type CrewResponder } from "../../../crew-types.js";
import type { Schedule } from "../../../../../src/schedule/schedule.js";
import { scrubSecrets } from "../../../../../src/runner/secret-scrub.js";
import { noLinks, readText } from "../../crew/ai-apps.js";
import { parseSkillMarkdown } from "../../skills.js";
import { SETUP_LIMITS, scrubBundle } from "../setup-file.js";
import { emptyBundle, type BundleAutomation, type BundleBot, type BundleChannel, type BundleMemory, type BundleSkill, type DetectedSource, type SetupBundle, type SetupSource } from "../types.js";
import { detectByReading, type Machine, type SetupSourceReader } from "./source.js";

/**
 * Other desktop bot apps on this computer. An app is found by listing the folders directly under the
 * home folder and the app-support folder and matching the sha256 of each entry name against the
 * registry; nothing else is searched. Only the files named below are opened, through the shared
 * readers (no links, a size cap, a single hard link): never an app's settings, secrets, cookies,
 * sessions, databases, attachments or `.env` files.
 */
export interface LocalBotAppEntry {
  id: string;
  /** Hashed directory names of a desktop bot app's data folder, nothing more. */
  folders: { under: "home" | "appSupport"; nameSha256: string }[];
  reader: "fullFolder" | "rosterCache";
}

// Entries are hashed directory names of desktop bot apps, nothing more.
export const LOCAL_BOT_APPS: readonly LocalBotAppEntry[] = [
  { id: "bot-app-1", reader: "fullFolder", folders: [
    { under: "home", nameSha256: "45415a72eef8f3f92d56f468129fefa45693cf23c0309d9654d5efb86d25e818" },
    { under: "home", nameSha256: "c6b86204dfa8b608fc8e31cca52642694c01a7762ff23f18286b66a7a05ee087" },
  ] },
  { id: "bot-app-2", reader: "rosterCache", folders: [
    { under: "appSupport", nameSha256: "edb1068f03be7b5b8c5ee5e812b349c7de908b024814757a1c508b0b757811f7" },
  ] },
];

const MAX_LISTING = 2_000;
const JSON_MAX = 32 * 1024 * 1024;
const SKILL_MAX = 96 * 1024;
const BOT_MEMORY_MAX = 2 * 1024 * 1024;
const NAME_MAX = 200;
const TEXT_MAX = 20_000;
const ROSTER_MAX_NAMES = 500;
/** The roster cache: one folder of slices, each a file named by the base32 of its id. */
const CACHE_FOLDER = "sand-client-persistence";
const SLICE_PREFIX = "sand.client.slice.account.";
const ROSTER_KIND = "roster.last-roster";

type Row = Record<string, unknown>;
const isRow = (value: unknown): value is Row => !!value && typeof value === "object" && !Array.isArray(value);
const rows = (value: unknown): Row[] => Array.isArray(value) ? value.filter(isRow) : [];
const text = (value: unknown, max: number): string => typeof value === "string" ? value.trim().slice(0, max) : "";
const sha256 = (value: string): string => createHash("sha256").update(value).digest("hex");
const SAFE_ID = /^[A-Za-z0-9_-]{1,128}$/;
const MODEL_ID = /^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}$/;

/** Up to `cap` entry names of a folder, without opening any of them. */
async function listNames(dir: string, cap = MAX_LISTING): Promise<string[]> {
  const names: string[] = [];
  try {
    const handle = await opendir(dir);
    for await (const entry of handle) {
      names.push(entry.name);
      if (names.length >= cap) break;
    }
  } catch { /* a folder that cannot be listed holds nothing */ }
  return names;
}

/** A real folder under the home folder, reached without crossing a link. */
async function realDir(home: string, path: string): Promise<boolean> {
  if (!await noLinks(home, path)) return false;
  const info = await lstat(path).catch(() => null);
  return !!info?.isDirectory();
}

function appSupportDirs({ home, platform }: Machine): string[] {
  const roaming = join(home, "AppData", "Roaming");
  switch (platform) {
    case "darwin": return [join(home, "Library", "Application Support"), roaming];
    case "win32": return [roaming];
    default: return [join(home, ".config"), roaming];
  }
}

/** The entry's data folder on this computer: the first registered folder found, in registry order. */
async function findFolder(machine: Machine, entry: LocalBotAppEntry): Promise<string | null> {
  const listings = new Map<string, Map<string, string>>();
  const hashed = async (base: string) => {
    let listing = listings.get(base);
    if (!listing) {
      const ok = base === machine.home || await realDir(machine.home, base);
      listing = new Map((ok ? await listNames(base) : []).map((name) => [sha256(name), name]));
      listings.set(base, listing);
    }
    return listing;
  };
  for (const folder of entry.folders) {
    for (const base of folder.under === "home" ? [machine.home] : appSupportDirs(machine)) {
      const name = (await hashed(base)).get(folder.nameSha256.toLowerCase());
      if (name && await realDir(machine.home, join(base, name))) return join(base, name);
    }
  }
  return null;
}

async function readJson(home: string, path: string): Promise<unknown> {
  const raw = await readText(home, path, JSON_MAX);
  if (raw === null) return undefined;
  try { return JSON.parse(raw); } catch { return undefined; }
}

/** A real file's text of at most `maxChars` characters; a longer file is skipped, not cut. */
async function readCapped(home: string, path: string, maxChars: number): Promise<string | null> {
  const raw = await readText(home, path, maxChars * 4);
  return raw !== null && raw.length <= maxChars ? raw : null;
}

/** A fresh memory file holds only the app's short template, which points at its topic folder. */
const isTemplate = (main: string) => main.length < 800 && /memory\/<[^>]+>\.md/.test(main);

async function readMemory(home: string, workspace: string): Promise<BundleMemory | undefined> {
  let budget = BOT_MEMORY_MAX;
  const fit = (value: string) => { const size = Buffer.byteLength(value); if (size > budget) return false; budget -= size; return true; };
  const rawMain = (await readCapped(home, join(workspace, "MEMORY.md"), SETUP_LIMITS.memoryMain)) ?? "";
  const main = isTemplate(rawMain) || !fit(rawMain) ? "" : rawMain.trim();
  const topics: BundleMemory["topics"] = [];
  const folder = join(workspace, "memory");
  if (await realDir(home, folder)) {
    for (const file of (await listNames(folder)).sort()) {
      if (topics.length >= SETUP_LIMITS.topics) break;
      if (!file.endsWith(".md") || file.startsWith(".") || file.length > NAME_MAX) continue;
      const path = join(folder, file);
      if (!(await lstat(path).catch(() => null))?.isFile()) continue;
      const body = await readCapped(home, path, SETUP_LIMITS.topic);
      if (body === null || !body.trim() || !fit(body)) continue;
      topics.push({ name: file.slice(0, -".md".length), text: body.trim() });
    }
  }
  return main || topics.length ? { main, topics } : undefined;
}

/** Each skill folder's SKILL.md under `root`; other files are counted, never opened. */
async function readSkills(home: string, root: string, origin: string, bot: string | undefined, out: BundleSkill[]): Promise<void> {
  if (!await realDir(home, root)) return;
  for (const name of (await listNames(root)).sort()) {
    if (out.length >= SETUP_LIMITS.skills) return;
    if (name.startsWith(".") || name.length > NAME_MAX) continue;
    const folder = join(root, name);
    if (!await realDir(home, folder)) continue;
    const source = await readText(home, join(folder, "SKILL.md"), SKILL_MAX);
    if (source === null) continue;
    try {
      const draft = parseSkillMarkdown(source);
      const leftOut = (await listNames(folder)).filter((entry) => entry !== "SKILL.md").length;
      out.push({ draft, origin: `${origin}/${name}`, leftOut, ...(bot ? { bot } : {}) });
    } catch { /* not a valid skill file */ }
  }
}

function bundleBot(record: Row): BundleBot | null {
  const name = text(record.name, NAME_MAX);
  if (!name) return null;
  const title = text(record.title, NAME_MAX);
  const description = text(record.description, TEXT_MAX);
  const instructions = text(record.soul, TEXT_MAX);
  const model = isRow(record.modelSelection) ? text(record.modelSelection.model, 200) : "";
  const color = typeof record.color === "string" && (crewColors as readonly string[]).includes(record.color) ? record.color as CrewColor : undefined;
  return {
    name, role: title || (description.split("\n")[0] ?? "").slice(0, NAME_MAX), personality: instructions || description,
    connectors: [], ...(color ? { color } : {}), ...(MODEL_ID.test(model) ? { sourceModel: model } : {}),
  };
}

/** The bot app's schedule as ours, when one of ours says the same; otherwise none. */
export function mapSchedule(value: unknown): { schedule: Schedule; timeZone?: string } | null {
  if (!isRow(value)) return null;
  const time = typeof value.time === "string" && /^\d{2}:\d{2}$/.test(value.time) ? value.time : null;
  switch (value.type) {
    case "daily": {
      if (!time) return null;
      const days = Array.isArray(value.weekdays) ? [...new Set(value.weekdays)].filter((day): day is number => Number.isInteger(day) && day >= 0 && day <= 6).sort() : [];
      if (days.length === 0 || days.length === 7) return { schedule: { kind: "daily", time } };
      if (days.join() === "1,2,3,4,5") return { schedule: { kind: "weekdays", time } };
      return { schedule: { kind: "weekly", time, days } };
    }
    case "interval": {
      const every = value.everyMinutes, start = value.anchorAt;
      if (value.weekdays !== undefined || value.window !== undefined || value.endsAt !== undefined) return null;
      if (!Number.isInteger(every) || (every as number) < 1 || typeof start !== "number" || !Number.isFinite(start)) return null;
      return { schedule: { kind: "interval", everyMinutes: every as number, startAt: start } };
    }
    case "cron": {
      const expression = text(value.expression, 200);
      if (expression.split(/\s+/).length !== 5) return null;
      const zone = text(value.timeZone, 64);
      return { schedule: { kind: "cron", expression }, ...(zone ? { timeZone: zone } : {}) };
    }
    default: return null;
  }
}

const RESPONDERS: Record<string, CrewResponder> = { member: "lead", everyone: "everyone", mentions: "mentioned", auto: "auto" };

function bundleChannel(room: Row, names: Map<string, string>): BundleChannel | null {
  if (room.dm === true || room.peopleOnly === true) return null;
  const name = text(room.name, NAME_MAX);
  const ids = Array.isArray(room.memberIds) ? room.memberIds.filter((id): id is string => typeof id === "string") : [];
  const known = ids.flatMap((id) => names.has(id) ? [names.get(id)!] : []);
  const responder = isRow(room.defaultResponder) ? room.defaultResponder : {};
  const leadId = responder.kind === "member" && typeof responder.botId === "string" ? responder.botId : ids[0];
  const lead = leadId !== undefined ? names.get(leadId) : undefined;
  if (!name || !lead) return null;
  return { name, lead, members: [...new Set(known.filter((member) => member !== lead))],
    responder: RESPONDERS[String(responder.kind)] ?? "lead", instructions: text(room.bulletin, SETUP_LIMITS.instructions) };
}

async function readFullFolder(machine: Machine, root: string, source: SetupSource): Promise<SetupBundle> {
  const { home } = machine;
  const bundle = emptyBundle(source);
  const names = new Map<string, string>();
  const taken = new Set<string>();
  for (const record of rows(await readJson(home, join(root, "bots.json")))) {
    if (bundle.bots.length >= SETUP_LIMITS.bots) break;
    // A stand-in for a bot kept in another place, or a hidden bot, is not this computer's to bring.
    if (record.home !== undefined || record.hidden === true) continue;
    const bot = bundleBot(record);
    if (!bot || taken.has(bot.name.toLowerCase())) continue;
    taken.add(bot.name.toLowerCase());
    const id = typeof record.id === "string" && SAFE_ID.test(record.id) ? record.id : null;
    if (id) {
      names.set(id, bot.name);
      const workspace = join(root, "workspaces", id);
      if (await realDir(home, workspace)) {
        const memory = await readMemory(home, workspace);
        if (memory) bot.memory = memory;
        await readSkills(home, join(workspace, "skills"), `workspaces/${id}/skills`, bot.name, bundle.skills);
      }
    }
    bundle.bots.push(bot);
  }
  await readSkills(home, join(root, "skills-library", "skills"), "skills-library/skills", undefined, bundle.skills);
  for (const room of rows(await readJson(home, join(root, "groups.json")))) {
    if (bundle.channels.length >= SETUP_LIMITS.channels) break;
    const channel = bundleChannel(room, names);
    if (channel) bundle.channels.push(channel);
  }
  const routines = await readJson(home, join(root, "routines.json"));
  for (const routine of rows(isRow(routines) ? routines.routines : undefined)) {
    if (bundle.automations.length >= SETUP_LIMITS.automations) break;
    const name = text(routine.name, NAME_MAX);
    const bot = typeof routine.botId === "string" ? names.get(routine.botId) : undefined;
    const instructions = text(routine.prompt, SETUP_LIMITS.instructions);
    if (!name || !bot || !instructions) continue;
    const mapped = mapSchedule(routine.schedule);
    const automation: BundleAutomation = { name, bot, instructions, ...(mapped ? { schedule: mapped.schedule } : {}), ...(mapped?.timeZone ? { timeZone: mapped.timeZone } : {}) };
    bundle.automations.push(automation);
  }
  return scrubBundle(bundle);
}

const BASE32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
/** Unpadded base32 (any case) to bytes; null on a letter outside the alphabet. */
function fromBase32(value: string): Uint8Array | null {
  const bytes: number[] = [];
  let carry = 0, held = 0;
  for (const letter of value.toUpperCase()) {
    const digit = BASE32.indexOf(letter);
    if (digit < 0) return null;
    carry = ((carry << 5) | digit) & 0xffff;
    held += 5;
    if (held >= 8) { held -= 8; bytes.push((carry >>> held) & 0xff); }
  }
  return Uint8Array.from(bytes);
}

/** Whether a cache file is the roster slice: its decoded id is the prefix, an account, and the roster kind. */
export function isRosterSlice(fileName: string): boolean {
  if (!fileName.endsWith(".blob") || fileName.length > 1_000) return false;
  const bytes = fromBase32(fileName.slice(0, -".blob".length));
  if (!bytes) return false;
  let id: string;
  try { id = new TextDecoder("utf-8", { fatal: true }).decode(bytes); } catch { return false; }
  if (!id.startsWith(SLICE_PREFIX)) return false;
  const rest = id.slice(SLICE_PREFIX.length);
  const dot = rest.indexOf(".");
  if (dot <= 0) return false;
  try { return decodeURIComponent(rest.slice(dot + 1)) === ROSTER_KIND; } catch { return false; }
}

/** The bot names in the roster slice; only that one file is opened. Null when the cache folder is not here. */
async function rosterNames(home: string, root: string): Promise<string[] | null> {
  const cache = join(root, CACHE_FOLDER);
  if (!await realDir(home, cache)) return null;
  const slice = (await listNames(cache)).find(isRosterSlice);
  if (!slice) return [];
  const envelope = await readJson(home, join(cache, slice));
  const value = isRow(envelope) && isRow(envelope.value) ? envelope.value : {};
  const found = new Set<string>();
  for (const row of rows(value.rows)) {
    if (found.size >= ROSTER_MAX_NAMES) break;
    if (row.isGroup === true) continue;
    const name = scrubSecrets(text(row.name, 10_000)).text.trim().slice(0, NAME_MAX);
    if (name) found.add(name);
  }
  return [...found];
}

function fullFolderReader(entry: LocalBotAppEntry, source: SetupSource): SetupSourceReader {
  const reader: SetupSourceReader = {
    id: `botApp:${entry.id}`,
    async read(machine) {
      const root = await findFolder(machine, entry);
      return root ? readFullFolder(machine, root, source) : null;
    },
    detect: (machine) => detectByReading(reader, machine),
  };
  return reader;
}

function rosterCacheReader(entry: LocalBotAppEntry, source: SetupSource): SetupSourceReader {
  const id = `botApp:${entry.id}`;
  const names = async (machine: Machine) => {
    const root = await findFolder(machine, entry);
    return root ? rosterNames(machine.home, root) : null;
  };
  return {
    id,
    async detect(machine): Promise<DetectedSource | null> {
      const botNames = await names(machine);
      if (!botNames?.length) return null;
      return { id, source, botNames, askEachBot: true,
        counts: { bots: botNames.length, skills: 0, connectors: 0, instructions: 0, memory: 0, automations: 0 } };
    },
    async read(machine) {
      // The bots live in the app's account, not on this computer: each one is brought by asking it.
      if (await names(machine) === null) return null;
      const bundle = emptyBundle(source);
      bundle.notes.push({ key: "setup.note.askEachBot" });
      return scrubBundle(bundle);
    },
  };
}

/** One reader per registry entry, with id `botApp:<entry id>`. */
export function localBotAppSources(registry: readonly LocalBotAppEntry[] = LOCAL_BOT_APPS): SetupSourceReader[] {
  return registry.map((entry) => {
    const source: SetupSource = { kind: "botApp", app: entry.id, label: "" };
    switch (entry.reader) {
      case "fullFolder": return fullFolderReader(entry, source);
      case "rosterCache": return rosterCacheReader(entry, source);
    }
  });
}
