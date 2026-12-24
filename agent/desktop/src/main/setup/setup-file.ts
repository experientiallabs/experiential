import { parse, stringify } from "yaml";
import { builtinConnectorIds, CONNECTOR_ID, crewAgentName, crewColors, type CrewColor } from "../../shared.js";
import { connectorDirectory } from "../../connector-directory.js";
import { scrubSecrets } from "../../../../src/runner/secret-scrub.js";
import {
  checkChannel, checkCrewFile, checkSkill, CREW_FILE_FORMAT, fail, isCrewFileError, isObject, list, onlyKeys, str, type CrewFile,
} from "../crew/share-format.js";
import { emptyBundle, type BundleAutomation, type BundleBot, type BundleConnector, type SetupBundle, type SetupSource } from "./types.js";
import type { Schedule } from "../../../../src/schedule/schedule.js";

/**
 * The setup file: version 2 of the Crew file (`exp-crew`, `.crew.md`) with kind `setup`. It carries a
 * whole setup: what every bot knows about the person, standing instructions, bots with their memory,
 * skills, connectors (never a key or token: only the names of values to fill in), automations,
 * channels and a few settings. Version 1 files (a bot, a channel, a team) still read. The same shape is
 * what "Ask your AI" asks an assistant to write, so the reader is strict: unknown keys, wrong types and
 * oversized text are refused with a message a person can act on, and nothing in it is ever run.
 * JSON is valid YAML, so a file may be plain JSON, YAML between --- lines, or either in a code fence.
 * Its JSON Schema is setup-file.schema.json beside this file.
 */
export const SETUP_KIND = "setup";
export const SETUP_FILE_VERSION = 2;
export const SETUP_MAX_BYTES = 8 * 1024 * 1024;
export const SETUP_LIMITS = {
  bots: 64, skills: 200, connectors: 64, automations: 100, channels: 32, topics: 50,
  person: 20_000, instructions: 50_000, memoryMain: 64_000, topic: 32_000, connectorArgs: 32, needs: 32,
} as const;
const SETUP_KEYS = ["format", "version", "kind", "name", "person", "instructions", "bots", "skills", "connectors", "automations", "channels", "settings"] as const;
const BOT_KEYS = ["name", "role", "personality", "color", "model", "connectors", "skills", "memory"] as const;
const URL_OK = /^https:\/\/[^\s]+$|^http:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?(?:\/[^\s]*)?$/;
/** Connectors a file may name by id: the built-in ones and the directory's. */
export const catalogIds: ReadonlySet<string> = new Set([...builtinConnectorIds, ...connectorDirectory.map((entry) => entry.id)]);

/** Where a setup text came from decides what it may hold: an assistant's answer may not add a command to run. */
export type SetupTrust = "file" | "ai";

/** The text of a file or an answer: frontmatter YAML, a fenced block, or a bare JSON/YAML document. */
function documentOf(text: string): unknown {
  if (Buffer.byteLength(text, "utf8") > SETUP_MAX_BYTES) fail("Setup files are at most 8 MB.");
  const clean = text.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").trim();
  const front = /^---\n([\s\S]*?)\n---(?:\n|$)/.exec(clean);
  const fenced = /```(?:json|ya?ml)?\n([\s\S]*?)\n```/.exec(clean);
  const braces = clean.indexOf("{") >= 0 ? clean.slice(clean.indexOf("{"), clean.lastIndexOf("}") + 1) : "";
  const body = front?.[1] ?? fenced?.[1] ?? (braces || clean);
  try { return parse(body, { maxAliasCount: 0, uniqueKeys: true, prettyErrors: false }); }
  catch (error) { return fail(`This is not a setup file: ${(error as Error).message.split("\n")[0]}`); }
}

function checkMemory(value: unknown, name: string): BundleBot["memory"] {
  if (value === undefined || value === null) return undefined;
  if (!isObject(value)) return fail(`${name}'s memory must be a mapping.`);
  onlyKeys(value, ["main", "topics"], `${name}'s memory`);
  const topics = list(value.topics, SETUP_LIMITS.topics, `${name}'s memory topics`).map((topic, at) => {
    const where = `${name}'s memory topic ${at + 1}`;
    if (!isObject(topic)) return fail(`${where} must be a mapping.`);
    onlyKeys(topic, ["name", "text"], where);
    return { name: str(topic.name, 60, `${where} name`), text: str(topic.text, SETUP_LIMITS.topic, `${where} text`) };
  });
  return { main: str(value.main, SETUP_LIMITS.memoryMain, `${name}'s memory`, false), topics };
}

function checkSetupBot(value: unknown, index: number): BundleBot & { ownSkills: ReturnType<typeof checkSkill>[] } {
  const where = `Bot ${index + 1}`;
  if (!isObject(value)) return fail(`${where} must be a mapping.`);
  onlyKeys(value, BOT_KEYS, where);
  const name = str(value.name, 40, `${where} name`);
  const color = value.color === undefined ? undefined : value.color;
  if (color !== undefined && !crewColors.includes(color as CrewColor)) fail(`${name}'s color must be one of ${crewColors.join(", ")}.`);
  const connectors = list(value.connectors, 20, `${name}'s connectors`).map((id) => typeof id === "string" && CONNECTOR_ID.test(id) ? id : fail(`${name} lists an invalid connector name.`));
  const ownSkills = list(value.skills, 24, `${name}'s skills`).map((skill, at) => checkSkill(skill, `${name}'s skill ${at + 1}`));
  const model = value.model === undefined || value.model === null ? undefined : str(value.model, 512, `${name}'s model`);
  const memory = checkMemory(value.memory, name);
  return { name, role: str(value.role, 80, `${name}'s role`, false), personality: str(value.personality, 24_000, `${name}'s personality`, false),
    ...(color ? { color: color as CrewColor } : {}), ...(model ? { model } : {}), connectors: [...new Set(connectors)], ...(memory ? { memory } : {}), ownSkills };
}

/** A connector a file names that cannot come in: left out with a note, so the rest of the setup still arrives. */
interface LeftOut { leftOut: "unknown" | "command"; name: string }

function checkConnector(value: unknown, index: number, trust: SetupTrust): BundleConnector | LeftOut {
  const where = `Connector ${index + 1}`;
  if (!isObject(value)) return fail(`${where} must be a mapping.`);
  onlyKeys(value, ["name", "catalog", "url", "transport", "command", "args", "needs"], where);
  const name = str(value.name, 32, `${where} name`);
  if (!CONNECTOR_ID.test(name)) fail(`${where} name must be lowercase letters, numbers, hyphens and underscores.`);
  const needs = list(value.needs, SETUP_LIMITS.needs, `${name}'s needs`).map((need) => {
    const text = str(need, 128, `${name}'s needs`);
    return /^[A-Za-z_][A-Za-z0-9_-]*$/.test(text) ? text : fail(`${name}'s needs lists names of keys, not values.`);
  });
  const base = { name, origin: "file", needs };
  if (value.catalog !== undefined) {
    const id = str(value.catalog, 32, `${name}'s catalog`);
    // Assistants guess at names ("hubspot"); one unknown name must not throw the whole answer away.
    if (!catalogIds.has(id)) return { leftOut: "unknown", name };
    return { ...base, catalogId: id };
  }
  if (value.url !== undefined) {
    const url = str(value.url, 2048, `${name}'s url`);
    if (!URL_OK.test(url)) fail(`${name}'s url must start with https://.`);
    const transport = value.transport === "sse" ? "sse" : "http";
    return { ...base, spec: { name, transport, url, ...(needs.length ? { headers: Object.fromEntries(needs.map((need) => [need, ""])) } : {}) } };
  }
  if (value.command !== undefined) {
    // An assistant's answer adds no command to run on this computer, even switched off: it is left out, and said so.
    if (trust === "ai") return { leftOut: "command", name };
    const command = str(value.command, 1024, `${name}'s command`);
    const args = list(value.args, SETUP_LIMITS.connectorArgs, `${name}'s args`).map((arg) => str(arg, 1024, `${name}'s args`));
    return { ...base, spec: { name, transport: "stdio", command, ...(args.length ? { args } : {}), ...(needs.length ? { env: Object.fromEntries(needs.map((need) => [need, ""])) } : {}) } };
  }
  return fail(`${name} needs a catalog name, a url or a command.`);
}

const TIME = /^(?:[01]\d|2[0-3]):[0-5]\d$/;
function checkSchedule(value: unknown, where: string): Schedule | undefined {
  if (value === undefined || value === null) return undefined;
  if (!isObject(value)) return fail(`${where} schedule must be a mapping.`);
  const time = () => { const text = str(value.time, 5, `${where} time`); return TIME.test(text) ? text : fail(`${where} time must look like 09:30.`); };
  switch (value.kind) {
    case "daily": onlyKeys(value, ["kind", "time"], where); return { kind: "daily", time: time() };
    case "weekdays": onlyKeys(value, ["kind", "time"], where); return { kind: "weekdays", time: time() };
    case "weekly": {
      onlyKeys(value, ["kind", "time", "days"], where);
      const days = list(value.days, 7, `${where} days`).map((day) => Number.isInteger(day) && (day as number) >= 0 && (day as number) <= 6 ? day as number : fail(`${where} days are 0 (Sunday) to 6.`));
      if (!days.length) fail(`${where} needs at least one day.`);
      return { kind: "weekly", time: time(), days: [...new Set(days)] };
    }
    case "interval": {
      onlyKeys(value, ["kind", "everyMinutes"], where);
      const every = value.everyMinutes;
      if (!Number.isInteger(every) || (every as number) < 5 || (every as number) > 60 * 24 * 31) fail(`${where} runs every 5 minutes to 31 days.`);
      return { kind: "interval", everyMinutes: every as number, startAt: Date.now() };
    }
    case "cron": {
      onlyKeys(value, ["kind", "expression"], where);
      const expression = str(value.expression, 120, `${where} cron`);
      if (expression.trim().split(/\s+/).length !== 5) fail(`${where} cron has five fields.`);
      return { kind: "cron", expression };
    }
    default: return fail(`${where} schedule kind must be daily, weekdays, weekly, interval or cron.`);
  }
}

function checkAutomation(value: unknown, index: number): BundleAutomation {
  const where = `Automation ${index + 1}`;
  if (!isObject(value)) return fail(`${where} must be a mapping.`);
  onlyKeys(value, ["name", "bot", "instructions", "schedule", "timeZone"], where);
  const schedule = checkSchedule(value.schedule, where);
  const timeZone = value.timeZone === undefined ? undefined : str(value.timeZone, 64, `${where} time zone`);
  return { name: str(value.name, 80, `${where} name`), bot: str(value.bot, 40, `${where} bot`), instructions: str(value.instructions, 8000, `${where} instructions`),
    ...(schedule ? { schedule } : {}), ...(timeZone ? { timeZone } : {}) };
}

/** A version 1 Crew file (a bot, a channel, a team) as a bundle. */
export function bundleOfCrewFile(file: CrewFile, source: SetupSource): SetupBundle {
  const bundle = emptyBundle(source);
  for (const bot of file.bots) {
    bundle.bots.push({ name: bot.name, role: bot.role, personality: bot.personality, color: bot.color, ...(bot.model ? { model: bot.model } : {}), connectors: bot.connectors });
    for (const skill of bot.skills) bundle.skills.push({ draft: skill, origin: bot.name, leftOut: 0, bot: bot.name });
  }
  bundle.channels = file.channels.map((channel) => ({ ...channel }));
  return bundle;
}

/** Reads a setup file or an assistant's answer into a bundle; throws an `isCrewFileError` error a person can act on. */
export function parseSetupText(text: string, source: SetupSource, trust: SetupTrust): SetupBundle {
  const data = documentOf(text);
  if (!isObject(data)) return fail("This is not a setup file: it should be one JSON object.");
  if (data.format !== CREW_FILE_FORMAT) fail(`This is not a setup file: its format should be "${CREW_FILE_FORMAT}".`);
  if (typeof data.version !== "number" || !Number.isInteger(data.version) || data.version < 1) fail("This setup file has no valid version.");
  if ((data.version as number) > SETUP_FILE_VERSION) fail("This file was made by a newer version of exp-code. Update the app to open it.");
  if (data.kind !== SETUP_KIND) return bundleOfCrewFile(checkCrewFile({ ...data, version: 1 }), source);
  if (data.version !== SETUP_FILE_VERSION) fail(`A setup file has version ${SETUP_FILE_VERSION}.`);
  onlyKeys(data, SETUP_KEYS, "The file");
  const bundle = emptyBundle(source);
  const person = str(data.person, SETUP_LIMITS.person, "About you", false);
  if (person) bundle.person = person;
  const instructions = str(data.instructions, SETUP_LIMITS.instructions, "Instructions", false);
  if (instructions) bundle.instructions.push({ origin: source.kind === "ai" ? "assistant" : "file", text: instructions });
  const bots = list(data.bots, SETUP_LIMITS.bots, "Bots").map(checkSetupBot);
  const byName = new Map<string, string>();
  for (const bot of bots) {
    const key = crewAgentName(bot);
    if (byName.has(key)) fail(`Two bots are named "${bot.name}".`);
    byName.set(key, bot.name);
    const { ownSkills, ...rest } = bot;
    bundle.bots.push(rest);
    for (const skill of ownSkills) bundle.skills.push({ draft: skill, origin: bot.name, leftOut: 0, bot: bot.name });
  }
  for (const [at, skill] of list(data.skills, SETUP_LIMITS.skills, "Skills").entries()) bundle.skills.push({ draft: checkSkill(skill, `Skill ${at + 1}`), origin: "file", leftOut: 0 });
  const checked = list(data.connectors, SETUP_LIMITS.connectors, "Connectors").map((value, at) => checkConnector(value, at, trust));
  const connectors = checked.filter((entry): entry is BundleConnector => !("leftOut" in entry));
  const unknown = checked.filter((entry): entry is LeftOut => "leftOut" in entry && entry.leftOut === "unknown").map((entry) => entry.name);
  const commands = checked.filter((entry): entry is LeftOut => "leftOut" in entry && entry.leftOut === "command").map((entry) => entry.name);
  if (unknown.length) bundle.notes.push({ key: "setup.note.unknownConnectors", params: { count: unknown.length, names: unknown.slice(0, 5).join(", ") } });
  if (commands.length) bundle.notes.push({ key: "setup.note.commandsLeftOut", params: { count: commands.length, names: commands.slice(0, 5).join(", ") } });
  if (new Set(connectors.map((entry) => entry.name)).size !== connectors.length) fail("Two connectors have the same name.");
  bundle.connectors = connectors;
  bundle.automations = list(data.automations, SETUP_LIMITS.automations, "Automations").map(checkAutomation);
  bundle.channels = list(data.channels, SETUP_LIMITS.channels, "Channels").map((channel, at) => checkChannel(channel, at, byName));
  if (data.settings !== undefined) {
    if (!isObject(data.settings)) fail("Settings must be a mapping.");
    const settings = data.settings as Record<string, unknown>;
    onlyKeys(settings, ["appearance"], "Settings");
    if (settings.appearance !== undefined && !["system", "light", "dark"].includes(settings.appearance as string)) fail("Settings appearance must be system, light or dark.");
    if (settings.appearance) bundle.settings = { appearance: settings.appearance as "system" | "light" | "dark" };
  }
  return scrubBundle(bundle);
}

export { isCrewFileError as isSetupFileError };

/** Removes secret-shaped text from every text field of a bundle and counts it (`secretsLeftOut`). */
export function scrubBundle(bundle: SetupBundle): SetupBundle {
  let count = 0;
  const clean = (text: string) => { const result = scrubSecrets(text); count += result.count; return result.text; };
  const out: SetupBundle = {
    ...bundle,
    ...(bundle.person !== undefined ? { person: clean(bundle.person) } : {}),
    instructions: bundle.instructions.map((entry) => ({ ...entry, text: clean(entry.text) })),
    bots: bundle.bots.map((bot) => ({ ...bot, role: clean(bot.role), personality: clean(bot.personality),
      ...(bot.memory ? { memory: { main: clean(bot.memory.main), topics: bot.memory.topics.map((topic) => ({ ...topic, text: clean(topic.text) })) } } : {}) })),
    skills: bundle.skills.map((skill) => ({ ...skill, draft: { ...skill.draft, description: clean(skill.draft.description), instructions: clean(skill.draft.instructions) } })),
    automations: bundle.automations.map((automation) => ({ ...automation, instructions: clean(automation.instructions) })),
    channels: bundle.channels.map((channel) => ({ ...channel, instructions: clean(channel.instructions) })),
    connectors: bundle.connectors.map((connector) => connector.spec?.args ? { ...connector, spec: { ...connector.spec, args: connector.spec.args.map(clean) } } : connector),
  };
  out.secretsLeftOut = bundle.secretsLeftOut + count;
  return out;
}

/** A bundle as a setup file: YAML frontmatter, multi-line text as literal blocks, and a short readable body. */
export function renderSetupFile(bundle: SetupBundle, name: string): string {
  const ownSkills = (bot: string) => bundle.skills.filter((skill) => skill.bot === bot).map((skill) => skillOut(skill.draft));
  const skillOut = (draft: SetupBundle["skills"][number]["draft"]) => ({ name: draft.name, description: draft.description,
    ...(draft.category ? { category: draft.category } : {}), ...(draft.manualOnly ? { manual: true } : {}), instructions: draft.instructions });
  const data = {
    format: CREW_FILE_FORMAT, version: SETUP_FILE_VERSION, kind: SETUP_KIND, name,
    ...(bundle.person ? { person: bundle.person } : {}),
    ...(bundle.instructions.length ? { instructions: bundle.instructions.map((entry) => entry.text).join("\n\n") } : {}),
    ...(bundle.bots.length ? { bots: bundle.bots.map((bot) => ({
      name: bot.name, ...(bot.role ? { role: bot.role } : {}), ...(bot.color ? { color: bot.color } : {}), ...(bot.model ? { model: bot.model } : {}),
      ...(bot.personality ? { personality: bot.personality } : {}), ...(bot.connectors.length ? { connectors: bot.connectors } : {}),
      ...(ownSkills(bot.name).length ? { skills: ownSkills(bot.name) } : {}),
      ...(bot.memory ? { memory: { main: bot.memory.main, ...(bot.memory.topics.length ? { topics: bot.memory.topics } : {}) } } : {}),
    })) } : {}),
    ...(bundle.skills.some((skill) => !skill.bot) ? { skills: bundle.skills.filter((skill) => !skill.bot).map((skill) => skillOut(skill.draft)) } : {}),
    ...(bundle.connectors.length ? { connectors: bundle.connectors.map(connectorOut) } : {}),
    ...(bundle.automations.length ? { automations: bundle.automations.map((automation) => ({ name: automation.name, bot: automation.bot, instructions: automation.instructions,
      ...(automation.schedule && scheduleOut(automation.schedule) ? { schedule: scheduleOut(automation.schedule) } : {}), ...(automation.timeZone ? { timeZone: automation.timeZone } : {}) })) } : {}),
    ...(bundle.channels.length ? { channels: bundle.channels.map((channel) => ({ name: channel.name, lead: channel.lead, members: channel.members, responder: channel.responder,
      ...(channel.instructions ? { instructions: channel.instructions } : {}) })) } : {}),
    ...(bundle.settings && Object.keys(bundle.settings).length ? { settings: bundle.settings } : {}),
  };
  const yaml = stringify(data, { blockQuote: "literal", lineWidth: 0, aliasDuplicateObjects: false });
  const lines = [`# ${name}`, "", ...bundle.bots.map((bot) => `- **${bot.name}**${bot.role ? `, ${bot.role}` : ""}`), "", "Open it in exp-code with Settings, Import and export."];
  return `---\n${yaml}---\n\n${lines.join("\n")}\n`;
}

function connectorOut(connector: BundleConnector): Record<string, unknown> {
  const needs = connector.needs.length ? { needs: connector.needs } : {};
  if (connector.catalogId) return { name: connector.name, catalog: connector.catalogId, ...needs };
  const spec = connector.spec!;
  if (spec.transport === "stdio") return { name: connector.name, command: spec.command, ...(spec.args?.length ? { args: spec.args } : {}), ...needs };
  return { name: connector.name, url: spec.url, ...(spec.transport === "sse" ? { transport: "sse" } : {}), ...needs };
}

/** Schedules a file can carry; a one-off or a calendar date stays behind (it would fire at a time that already passed). */
function scheduleOut(schedule: Schedule): Record<string, unknown> | undefined {
  switch (schedule.kind) {
    case "daily": case "weekdays": return { kind: schedule.kind, time: schedule.time };
    case "weekly": return { kind: "weekly", time: schedule.time, days: schedule.days };
    case "interval": return { kind: "interval", everyMinutes: Math.max(5, schedule.everyMinutes) };
    case "cron": return { kind: "cron", expression: schedule.expression };
    default: return undefined;
  }
}

/** A file name for a setup file. */
export const setupFileName = (name: string): string => `${crewAgentName({ name }).slice(0, 60) || "setup"}.crew.md`;
