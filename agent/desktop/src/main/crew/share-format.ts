import { parse, stringify } from "yaml";
import { CONNECTOR_ID, crewAgentName, crewColors, crewResponders, skillCategory, type CrewColor, type CrewResponder, type SkillDraft } from "../../shared.js";

/**
 * The Crew file: one portable Markdown file with YAML frontmatter that carries a bot, a channel or
 * a whole team. The frontmatter is the definition; the Markdown body is free notes for people.
 *
 * Only profile fields travel: names, roles, personalities, colors, models, skills, the connector
 * ids a bot uses (never an account or a key), and channel structure. Ids, conversations, memory,
 * files, pictures, project folders, feature data and credentials never do.
 */
export const CREW_FILE_FORMAT = "exp-crew";
export const CREW_FILE_VERSION = 1;
export const CREW_FILE_EXTENSION = ".crew.md";
export const MAX_FILE_BYTES = 1024 * 1024;
export const MAX_BOTS = 32;
export const MAX_CHANNELS = 16;
export const MAX_SKILLS_PER_BOT = 24;
export const MAX_CONNECTORS_PER_BOT = 20;
const MAX_CHANNEL_MEMBERS = 7;
const SKILL_NAME = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

export const crewFileKinds = ["bot", "channel", "team"] as const;
export type CrewFileKind = typeof crewFileKinds[number];
export type CrewFileSkill = SkillDraft;
export interface CrewFileBot {
  name: string;
  role: string;
  personality: string;
  color: CrewColor;
  /** A gateway model id; an import uses the account's default model when it is missing or unavailable. */
  model?: string;
  /** Connector ids (`github`, `linear`, ...) the bot uses. An import connects nothing by itself. */
  connectors: string[];
  skills: CrewFileSkill[];
}
export interface CrewFileChannel {
  name: string;
  /** Bot names from this file. */
  lead: string;
  members: string[];
  responder: CrewResponder;
  instructions: string;
}
export interface CrewFile {
  kind: CrewFileKind;
  name: string;
  description: string;
  /** The Markdown body. */
  notes: string;
  bots: CrewFileBot[];
  channels: CrewFileChannel[];
}

/** Shapes of credentials that never belong in a shared file. */
const SECRET_PATTERNS: readonly RegExp[] = [
  /-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----/g,
  /\bxpl(?:admin)?_[A-Za-z0-9_-]{12,}/g,
  /\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}/g,
  /\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}/g,
  /\bgithub_pat_[A-Za-z0-9_]{30,}/g,
  /\bxox[abeprs]-[A-Za-z0-9-]{10,}/g,
  /\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/g,
  /\bAIza[0-9A-Za-z_-]{35}\b/g,
  /\b(?:sk|rk|pk)_live_[A-Za-z0-9]{16,}/g,
  /\bglpat-[A-Za-z0-9_-]{20,}/g,
  /\bBearer\s+[A-Za-z0-9._~+/-]{24,}=*/g,
];
export const SECRET_PLACEHOLDER = "[secret removed]";

/** The text with every credential-shaped run replaced, and how many were found. */
export function scrubSecrets(text: string): { text: string; count: number } {
  let count = 0;
  let result = text;
  for (const pattern of SECRET_PATTERNS) result = result.replace(pattern, () => { count += 1; return SECRET_PLACEHOLDER; });
  return { text: result, count };
}

/** Every text field of a file scrubbed; `count` is the number of secrets removed. */
export function scrubFile(file: CrewFile): { file: CrewFile; count: number } {
  let count = 0;
  const clean = (text: string) => { const result = scrubSecrets(text); count += result.count; return result.text; };
  const scrubbed: CrewFile = {
    ...file, name: clean(file.name), description: clean(file.description), notes: clean(file.notes),
    bots: file.bots.map((bot) => ({ ...bot, role: clean(bot.role), personality: clean(bot.personality),
      skills: bot.skills.map((skill) => ({ ...skill, description: clean(skill.description), instructions: clean(skill.instructions) })) })),
    channels: file.channels.map((channel) => ({ ...channel, instructions: clean(channel.instructions) })),
  };
  return { file: scrubbed, count };
}

type Raw = Record<string, unknown>;
class CrewFileError extends Error {}
const fail = (message: string): never => { throw new CrewFileError(message); };
const isObject = (value: unknown): value is Raw => !!value && typeof value === "object" && !Array.isArray(value);

function onlyKeys(value: Raw, allowed: readonly string[], where: string): void {
  const extra = Object.keys(value).find((key) => !allowed.includes(key));
  if (extra !== undefined) fail(`${where} has an unknown field "${extra}".`);
}
function str(value: unknown, limit: number, where: string, required = true): string {
  if (value === undefined || value === null) return required ? fail(`${where} is missing.`) : "";
  if (typeof value !== "string" || value.includes("\0")) return fail(`${where} must be text.`);
  const text = value.trim();
  if (required && !text) fail(`${where} is empty.`);
  if (text.length > limit) fail(`${where} is longer than ${limit.toLocaleString("en-US")} characters.`);
  return text;
}
function list(value: unknown, limit: number, where: string): unknown[] {
  if (value === undefined || value === null) return [];
  if (!Array.isArray(value)) return fail(`${where} must be a list.`);
  if (value.length > limit) fail(`${where} has more than ${limit} entries.`);
  return value;
}

function checkSkill(value: unknown, where: string): CrewFileSkill {
  if (!isObject(value)) return fail(`${where} must be a mapping.`);
  onlyKeys(value, ["name", "description", "instructions", "category", "manual"], where);
  const name = str(value.name, 64, `${where} name`);
  if (!SKILL_NAME.test(name)) fail(`${where} name must be lowercase letters, numbers and hyphens.`);
  const category = value.category === undefined ? undefined : skillCategory(value.category) ?? fail(`${where} has an unknown category.`);
  if (value.manual !== undefined && typeof value.manual !== "boolean") fail(`${where} manual must be true or false.`);
  return { name, description: str(value.description, 1024, `${where} description`), instructions: str(value.instructions, 20_000, `${where} instructions`),
    ...(category ? { category } : {}), ...(value.manual === true ? { manualOnly: true as const } : {}) };
}

function checkBot(value: unknown, index: number): CrewFileBot {
  const where = `Bot ${index + 1}`;
  if (!isObject(value)) return fail(`${where} must be a mapping.`);
  onlyKeys(value, ["name", "role", "personality", "color", "model", "connectors", "skills"], where);
  const name = str(value.name, 40, `${where} name`);
  const color = value.color === undefined ? "green" : value.color;
  if (!crewColors.includes(color as CrewColor)) fail(`${name}'s color must be one of ${crewColors.join(", ")}.`);
  const connectors = list(value.connectors, MAX_CONNECTORS_PER_BOT, `${name}'s connectors`).map((id) => {
    if (typeof id !== "string" || !CONNECTOR_ID.test(id)) return fail(`${name} lists an invalid connector id.`);
    return id;
  });
  const skills = list(value.skills, MAX_SKILLS_PER_BOT, `${name}'s skills`).map((skill, at) => checkSkill(skill, `${name}'s skill ${at + 1}`));
  const names = new Set<string>();
  for (const skill of skills) { if (names.has(skill.name)) fail(`${name} has two skills named "${skill.name}".`); names.add(skill.name); }
  const model = value.model === undefined || value.model === null ? undefined : str(value.model, 512, `${name}'s model`);
  return { name, role: str(value.role, 80, `${name}'s role`, false), personality: str(value.personality, 4000, `${name}'s personality`, false),
    color: color as CrewColor, ...(model ? { model } : {}), connectors: [...new Set(connectors)], skills };
}

function checkChannel(value: unknown, index: number, bots: ReadonlyMap<string, string>): CrewFileChannel {
  const where = `Channel ${index + 1}`;
  if (!isObject(value)) return fail(`${where} must be a mapping.`);
  onlyKeys(value, ["name", "lead", "members", "responder", "instructions"], where);
  const name = str(value.name, 60, `${where} name`);
  const bot = (reference: unknown, role: string) => {
    const label = str(reference, 40, `${name}'s ${role}`);
    return bots.get(crewAgentName({ name: label })) ?? fail(`${name}'s ${role} "${label}" is not a bot in this file.`);
  };
  const lead = bot(value.lead, "lead");
  const members = [...new Set(list(value.members, MAX_CHANNEL_MEMBERS + 1, `${name}'s members`).map((member) => bot(member, "member")))].filter((member) => member !== lead);
  if (!members.length) fail(`${name} needs at least one member besides its lead.`);
  if (members.length > MAX_CHANNEL_MEMBERS) fail(`${name} has more than ${MAX_CHANNEL_MEMBERS} members besides its lead.`);
  const responder = value.responder ?? "lead";
  if (!crewResponders.includes(responder as CrewResponder)) fail(`${name}'s responder must be one of ${crewResponders.join(", ")}.`);
  return { name, lead, members, responder: responder as CrewResponder, instructions: str(value.instructions, 4000, `${name}'s instructions`, false) };
}

/** Checks a decoded definition: limits, references, and that the kind matches the contents. */
export function checkCrewFile(value: unknown, notes = ""): CrewFile {
  if (!isObject(value)) return fail("This is not a Crew file.");
  onlyKeys(value, ["format", "version", "kind", "name", "description", "bots", "channels"], "The file");
  if (value.format !== CREW_FILE_FORMAT) fail(`This is not a Crew file: its format should be "${CREW_FILE_FORMAT}".`);
  if (typeof value.version !== "number" || !Number.isInteger(value.version) || value.version < 1) fail("This Crew file has no valid version.");
  if ((value.version as number) > CREW_FILE_VERSION) fail("This Crew file was made by a newer version of exp-code. Update the app to open it.");
  if (!crewFileKinds.includes(value.kind as CrewFileKind)) fail(`The file's kind must be one of ${crewFileKinds.join(", ")}.`);
  const kind = value.kind as CrewFileKind;
  const bots = list(value.bots, MAX_BOTS, "Bots").map(checkBot);
  const byName = new Map<string, string>();
  for (const bot of bots) {
    const key = crewAgentName(bot);
    if (byName.has(key)) fail(`Two bots in this file are named "${bot.name}".`);
    byName.set(key, bot.name);
  }
  const channels = list(value.channels, MAX_CHANNELS, "Channels").map((channel, index) => checkChannel(channel, index, byName));
  if (!bots.length) fail("This Crew file has no bots.");
  if (kind === "bot" && (bots.length !== 1 || channels.length)) fail("A bot file holds exactly one bot and no channels.");
  if (kind === "channel" && channels.length !== 1) fail("A channel file holds exactly one channel and its bots.");
  const name = str(value.name ?? (kind === "bot" ? bots[0]!.name : channels[0]?.name), 60, "The file's name");
  if (notes.length > 20_000) fail("The file's notes are longer than 20,000 characters.");
  return { kind, name, description: str(value.description, 280, "The description", false), notes, bots, channels };
}

/** Reads a Crew file's text; throws a message a person can act on when it is not one. */
export function parseCrewFile(text: string): CrewFile {
  if (Buffer.byteLength(text, "utf8") > MAX_FILE_BYTES) fail("Crew files are at most 1 MB.");
  const clean = text.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  const match = /^---\n([\s\S]*?)\n---(?:\n|$)/.exec(clean);
  if (!match) return fail("This is not a Crew file: it has no YAML frontmatter between --- lines.");
  let data: unknown;
  try { data = parse(match[1]!, { maxAliasCount: 0, uniqueKeys: true, prettyErrors: false }); }
  catch (error) { return fail(`The file's frontmatter is not valid YAML: ${(error as Error).message.split("\n")[0]}`); }
  return checkCrewFile(data, clean.slice(match[0].length).trim());
}

/** Whether an error came from reading a Crew file (its message is meant for the user). */
export const isCrewFileError = (error: unknown): error is Error => error instanceof CrewFileError;

/** The file's text: frontmatter in a stable field order, multi-line text as literal blocks. */
export function renderCrewFile(file: CrewFile): string {
  const data = {
    format: CREW_FILE_FORMAT, version: CREW_FILE_VERSION, kind: file.kind, name: file.name,
    ...(file.description ? { description: file.description } : {}),
    bots: file.bots.map((bot) => ({
      name: bot.name, ...(bot.role ? { role: bot.role } : {}), color: bot.color, ...(bot.model ? { model: bot.model } : {}),
      ...(bot.personality ? { personality: bot.personality } : {}),
      ...(bot.connectors.length ? { connectors: bot.connectors } : {}),
      ...(bot.skills.length ? { skills: bot.skills.map((skill) => ({ name: skill.name, description: skill.description,
        ...(skill.category ? { category: skill.category } : {}), ...(skill.manualOnly ? { manual: true } : {}), instructions: skill.instructions })) } : {}),
    })),
    ...(file.channels.length ? { channels: file.channels.map((channel) => ({
      name: channel.name, lead: channel.lead, members: channel.members, responder: channel.responder,
      ...(channel.instructions ? { instructions: channel.instructions } : {}),
    })) } : {}),
  };
  const yaml = stringify(data, { blockQuote: "literal", lineWidth: 0, aliasDuplicateObjects: false });
  return `---\n${yaml}---\n${file.notes ? `\n${file.notes.trim()}\n` : ""}`;
}

/** Notes for a new export: a short description of what the file holds, for someone reading it on GitHub. */
export function defaultNotes(file: Pick<CrewFile, "kind" | "name" | "description" | "bots" | "channels">): string {
  const lines = [`# ${file.name}`, ""];
  if (file.description) lines.push(file.description, "");
  lines.push(...file.bots.map((bot) => `- **${bot.name}**${bot.role ? `, ${bot.role}` : ""}`));
  for (const channel of file.channels) lines.push("", `${channel.name}: ${channel.lead} leads ${channel.members.join(", ")}.`);
  lines.push("", "Open it in exp-code Crew with Import, or run `exp-code crew apply <file>`.");
  return lines.join("\n");
}

/** A file name for a Crew file: lowercase words joined by hyphens, with the Crew extension. */
export function crewFileName(name: string): string {
  return `${crewAgentName({ name }).slice(0, 60) || "crew"}${CREW_FILE_EXTENSION}`;
}
