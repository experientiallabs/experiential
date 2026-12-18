import { randomUUID } from "node:crypto";
import { rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { crewAgentName, type CrewBot, type CrewChat, type CrewColor, type SkillDraft } from "../../shared.js";
import type { CrewFeatureContext } from "../crew-features/types.js";
import { checkedInstallUrl } from "../crew-features/shell/deep-links.js";
import { ControlError } from "./control.js";
import { applyImport, buildCrewFile, planImport, pruneList, type ExportTarget, type ImportPlan, type ImportResult } from "./share-build.js";
import { crewFileName, isCrewFileError, parseCrewFile, renderCrewFile, type CrewFile, type CrewFileKind } from "./share-format.js";
import { readPrivateGitHubCrewFiles } from "./share-github.js";
import { readCrewFileAtUrl, readCrewFileText, readCrewFolder, readGitHubCrewFiles, type FoundCrewFile } from "./share-sources.js";
import { builtinTemplates } from "./templates.js";
import { renderTranscript } from "./transcript.js";

/** What an export holds, for the export dialog. */
export interface ExportSummary {
  kind: CrewFileKind;
  name: string;
  fileName: string;
  bots: { name: string; role: string; color: CrewColor; model?: string; skills: string[]; connectors: string[] }[];
  channels: { name: string; lead: string; members: string[] }[];
  removedSecrets: number;
}
/** A template in the gallery: bundled with the app, or saved by the user. */
export interface TemplateCard {
  id: string;
  source: "builtin" | "saved";
  kind: CrewFileKind;
  name: string;
  description: string;
  bots: { name: string; role: string; color: CrewColor }[];
  channels: string[];
  skills: number;
  savedAt?: number;
}
/** Where to read Crew files from. */
export type ImportSource = { type: "file" } | { type: "folder" } | { type: "github"; url: string } | { type: "template"; id: string } | { type: "text"; text: string; label: string }
  /** An https address from an install link (the shell checked it). */
  | { type: "url"; url: string };
/** A Crew file found in a source, kept in the app until it is reviewed or installed. */
export interface ImportCandidate { token: string; label: string; kind: CrewFileKind; name: string; description: string; bots: number; channels: number }
export interface InstallOutcome { result: Omit<ImportResult, "bots" | "channels"> & { bots: string[]; channels: string[] }; open: CrewChat | null }
/** A single-bot template offered as a "Starting role" in the bot editor. */
export interface BotPreset { id: string; source: "builtin" | "saved"; name: string; role: string; color: CrewColor; personality: string; skills: string[] }
export interface ControlInfo { running: boolean; dataDir: string; cli: string; mcpConfig: string }

interface SavedTemplate { id: string; savedAt: number; markdown: string }
const MAX_SAVED_TEMPLATES = 50;
const MAX_CANDIDATES = 40;
const TEMPLATES_FILE = "templates.json";
const pendingFile = (botId: string) => `pending-${botId}.json`;

function summaryOf(file: CrewFile): Omit<TemplateCard, "id" | "source"> {
  return { kind: file.kind, name: file.name, description: file.description, bots: file.bots.map(({ name, role, color }) => ({ name, role, color })),
    channels: file.channels.map((channel) => channel.name), skills: file.bots.reduce((total, bot) => total + bot.skills.length, 0) };
}

/** Export, templates, import review and install, pending skills and conversation export for Crew. */
export class ShareService {
  private readonly candidates = new Map<string, FoundCrewFile>();
  controlRunning = false;
  constructor(private readonly ctx: CrewFeatureContext) {}

  private get app() { return this.ctx.app; }

  async build(target: ExportTarget): Promise<{ file: CrewFile; markdown: string; removed: number }> {
    const { file, removed } = await buildCrewFile(target, this.ctx.roster(), this.app);
    return { file, markdown: renderCrewFile(file), removed };
  }

  async summary(target: ExportTarget): Promise<ExportSummary> {
    const { file, removed } = await this.build(target);
    return { kind: file.kind, name: file.name, fileName: crewFileName(file.name), removedSecrets: removed,
      bots: file.bots.map((bot) => ({ name: bot.name, role: bot.role, color: bot.color, ...(bot.model ? { model: bot.model } : {}), skills: bot.skills.map((skill) => skill.name), connectors: bot.connectors })),
      channels: file.channels.map(({ name, lead, members }) => ({ name, lead, members })) };
  }

  async exportText(target: ExportTarget): Promise<{ markdown: string; fileName: string; removedSecrets: number }> {
    const { file, markdown, removed } = await this.build(target);
    return { markdown, fileName: crewFileName(file.name), removedSecrets: removed };
  }

  /** Asks where to save, then writes the file. Null when the user cancels. */
  async saveFile(target: ExportTarget): Promise<{ path: string; removedSecrets: number } | null> {
    const { file, markdown, removed } = await this.build(target);
    const path = await this.app.dialogs.save({ title: `Export ${file.name}`, defaultName: crewFileName(file.name), filters: [{ name: "Crew file", extensions: ["md"] }] });
    if (!path) return null;
    await writeFile(path, markdown, { mode: 0o644 });
    return { path, removedSecrets: removed };
  }

  private async saved(): Promise<SavedTemplate[]> {
    const list = await this.ctx.readJson<SavedTemplate[]>(TEMPLATES_FILE, []);
    return Array.isArray(list) ? list : [];
  }

  async saveTemplate(target: ExportTarget): Promise<TemplateCard> {
    const { file, markdown } = await this.build(target);
    const list = await this.saved();
    if (list.length >= MAX_SAVED_TEMPLATES) throw new Error(`You can keep up to ${MAX_SAVED_TEMPLATES} templates. Remove one first.`);
    const entry: SavedTemplate = { id: randomUUID(), savedAt: Date.now(), markdown };
    await this.ctx.writeJson(TEMPLATES_FILE, [entry, ...list]);
    this.ctx.emit("templates-changed");
    return { id: entry.id, source: "saved", savedAt: entry.savedAt, ...summaryOf(file) };
  }

  async templates(): Promise<TemplateCard[]> {
    const saved = (await this.saved()).flatMap((entry): TemplateCard[] => {
      try { return [{ id: entry.id, source: "saved", savedAt: entry.savedAt, ...summaryOf(parseCrewFile(entry.markdown)) }]; } catch { return []; }
    });
    return [...saved, ...builtinTemplates.map((template): TemplateCard => ({ id: template.id, source: "builtin", ...summaryOf(template.file) }))];
  }

  async removeTemplate(id: unknown): Promise<void> {
    if (typeof id !== "string") throw new Error("Choose a template.");
    const list = await this.saved();
    if (!list.some((entry) => entry.id === id)) throw new Error("Only templates you saved can be removed.");
    await this.ctx.writeJson(TEMPLATES_FILE, list.filter((entry) => entry.id !== id));
    this.ctx.emit("templates-changed");
  }

  /** Bot templates (bundled and saved) as starting roles for a new bot. */
  async presets(): Promise<BotPreset[]> {
    const toPreset = (id: string, source: BotPreset["source"], file: CrewFile): BotPreset[] => file.kind !== "bot" ? [] : [{
      id, source, name: file.bots[0]!.name, role: file.bots[0]!.role, color: file.bots[0]!.color, personality: file.bots[0]!.personality, skills: file.bots[0]!.skills.map((skill) => skill.name) }];
    const saved = (await this.saved()).flatMap((entry) => { try { return toPreset(entry.id, "saved", parseCrewFile(entry.markdown)); } catch { return []; } });
    return [...builtinTemplates.flatMap((template) => toPreset(template.id, "builtin", template.file)), ...saved];
  }

  /** Gives a bot made from a starting role that role's skills. The user chose the role, so they are on at once. */
  async applyPreset(botId: unknown, presetId: unknown): Promise<number> {
    const bot = this.bot(botId);
    const builtin = builtinTemplates.find((template) => template.id === presetId)?.file;
    const saved = builtin ? undefined : (await this.saved()).find((entry) => entry.id === presetId);
    const file = builtin ?? (saved ? parseCrewFile(saved.markdown) : undefined);
    if (!file || file.kind !== "bot") throw new Error("This starting role no longer exists.");
    const present = new Set((await this.app.skills.list(bot.conversationId)).filter((skill) => skill.scope === "chat").map((skill) => skill.name));
    let added = 0;
    for (const skill of file.bots[0]!.skills) if (!present.has(skill.name)) { await this.app.skills.add(bot.conversationId, skill); added += 1; }
    return added;
  }

  /** Keeps found files for review and describes them. Files that are not Crew files say why. */
  private remember(found: FoundCrewFile[]): ImportCandidate[] {
    return found.map((entry) => {
      const file = parseCrewFile(entry.text);
      const token = randomUUID();
      this.candidates.set(token, entry);
      while (this.candidates.size > MAX_CANDIDATES) this.candidates.delete(this.candidates.keys().next().value!);
      return { token, label: entry.label, kind: file.kind, name: file.name, description: file.description, bots: file.bots.length, channels: file.channels.length };
    });
  }

  async open(source: ImportSource, signal?: AbortSignal): Promise<ImportCandidate[]> {
    switch (source?.type) {
      case "file": {
        const path = await this.app.dialogs.open({ title: "Import a Crew file", filters: [{ name: "Crew file", extensions: ["md"] }] });
        if (!path) return [];
        return this.remember([{ label: path.split("/").at(-1)!, text: await readCrewFileText(path) }]);
      }
      case "folder": {
        const path = await this.app.dialogs.open({ title: "Import from a folder", folder: true });
        return path ? this.remember(await readCrewFolder(path)) : [];
      }
      case "github":
        if (typeof source.url !== "string" || source.url.length > 2000) throw new Error("Paste a GitHub link.");
        try { return this.remember(await readGitHubCrewFiles(source.url, fetch, signal)); }
        catch (error) {
          // A private repository: read it through the user's GitHub connector when it is connected.
          if (!/no public file/.test((error as Error).message)) throw error;
          const github = (await this.app.connectors().catch(() => [])).find((entry) => entry.id === "github" && entry.connectionId);
          if (!github) throw new Error(`${(error as Error).message} Connect GitHub in Settings, Connectors to import from your private repositories.`);
          return this.remember(await readPrivateGitHubCrewFiles(source.url, (tool, args) => this.app.callConnectorTool("github", tool, args, signal)));
        }
      case "template": {
        const builtin = builtinTemplates.find((template) => template.id === source.id);
        if (builtin) return this.remember([{ label: builtin.file.name, text: renderCrewFile(builtin.file) }]);
        const saved = (await this.saved()).find((entry) => entry.id === source.id);
        if (!saved) throw new Error("This template no longer exists.");
        return this.remember([{ label: parseCrewFile(saved.markdown).name, text: saved.markdown }]);
      }
      case "url": {
        const checked = typeof source.url === "string" ? checkedInstallUrl(source.url) : null;
        if (!checked) throw new Error("Only https links to a public address can be installed.");
        return this.remember(await readCrewFileAtUrl(checked, fetch, signal));
      }
      case "text":
        if (typeof source.text !== "string" || typeof source.label !== "string") throw new Error("Paste a Crew file.");
        return this.remember([{ label: source.label.slice(0, 120), text: source.text }]);
      default: throw new Error("Choose where to import from.");
    }
  }

  private candidate(token: unknown): CrewFile {
    const found = typeof token === "string" ? this.candidates.get(token) : undefined;
    if (!found) throw new Error("This import expired. Open the file again.");
    return parseCrewFile(found.text);
  }

  private async plan(file: CrewFile, mode: "add" | "apply"): Promise<ImportPlan> {
    const [models, connectors] = await Promise.all([this.app.models(), this.app.connectors().catch(() => [])]);
    return planImport(file, this.ctx.roster(), models, connectors, mode);
  }

  review(token: unknown): Promise<ImportPlan> {
    return this.plan(this.candidate(token), "add");
  }

  private pending = {
    add: async (botId: string, skills: readonly SkillDraft[]) => {
      const current = await this.pendingSkills(botId);
      const names = new Set(skills.map((skill) => skill.name));
      await this.ctx.writeJson(pendingFile(botId), [...current.filter((skill) => !names.has(skill.name)), ...skills]);
    },
    restore: async (botId: string, previous: readonly SkillDraft[]) => {
      if (previous.length) await this.ctx.writeJson(pendingFile(botId), previous);
      else await rm(join(this.ctx.dataDir, pendingFile(botId)), { force: true });
    },
    list: async (botId: string) => {
      const list = await this.ctx.readJson<SkillDraft[]>(pendingFile(botId), []);
      return Array.isArray(list) ? list : [];
    },
  };

  async install(token: unknown, options: { enableSkills?: unknown } = {}): Promise<InstallOutcome> {
    const file = this.candidate(token);
    const plan = await this.plan(file, "add");
    const result = await applyImport(plan, file, this.app, () => this.ctx.roster(), this.pending, options?.enableSkills === true);
    if (typeof token === "string") this.candidates.delete(token);
    this.ctx.emit("roster-changed");
    const open: CrewChat | null = result.channels[0] ? { kind: "channel", id: result.channels[0].id } : result.bots[0] ? { kind: "bot", id: result.bots[0].id } : null;
    return { result: { ...result, bots: result.bots.map((bot) => bot.name), channels: result.channels.map((channel) => channel.name) }, open };
  }

  /** The CLI's `apply`: update bots and channels by name and add the rest. A dry run changes nothing. */
  async applyText(markdown: string, options: { dryRun: boolean; enableSkills: boolean; prune?: boolean }): Promise<{ plan: ImportPlan; result?: InstallOutcome["result"] & { removed: string[] } }> {
    let file: CrewFile;
    try { file = parseCrewFile(markdown); }
    catch (error) { throw isCrewFileError(error) ? new ControlError("invalid", error.message) : error; }
    const plan = await this.plan(file, "apply");
    if (options.prune) plan.removals = pruneList(plan, this.ctx.roster());
    if (options.dryRun) return { plan };
    const result = await applyImport(plan, file, this.app, () => this.ctx.roster(), this.pending, options.enableSkills);
    // Removals go last, after everything else applied, because a removed chat cannot come back.
    const removed: string[] = [];
    for (const entry of plan.removals ?? []) {
      if (entry.kind === "channel") await this.app.roster.removeChannel(entry.id, true);
      else await this.app.roster.removeBot(entry.id, true);
      removed.push(entry.name);
    }
    this.ctx.emit("roster-changed");
    return { plan, result: { ...result, bots: result.bots.map((bot) => bot.name), channels: result.channels.map((channel) => channel.name), removed } };
  }

  async pendingSkills(botId: unknown): Promise<SkillDraft[]> {
    const bot = this.bot(botId);
    const list = await this.ctx.readJson<SkillDraft[]>(pendingFile(bot.id), []);
    return Array.isArray(list) ? list : [];
  }

  private bot(id: unknown): CrewBot {
    const bot = this.ctx.roster().bots.find((entry) => entry.id === id);
    if (!bot) throw new Error("This bot no longer exists.");
    return bot;
  }

  /** Turns on waiting skills (all of them when `names` is null): they join the bot's own skills. */
  async enableSkills(botId: unknown, names: unknown): Promise<number> {
    const bot = this.bot(botId);
    const list = await this.pendingSkills(bot.id);
    const chosen = names === null ? list : Array.isArray(names) ? list.filter((skill) => names.includes(skill.name)) : [];
    const present = new Set((await this.app.skills.list(bot.conversationId)).filter((skill) => skill.scope === "chat").map((skill) => skill.name));
    const done: string[] = [];
    try {
      for (const skill of chosen) {
        if (present.has(skill.name)) throw new Error(`${bot.name} already has a skill named "${skill.name}". Rename or remove it first.`);
        await this.app.skills.add(bot.conversationId, skill);
        done.push(skill.name);
      }
    } finally { await this.ctx.writeJson(pendingFile(bot.id), list.filter((skill) => !done.includes(skill.name))); this.ctx.emit("skills-changed", { botId: bot.id }); }
    return done.length;
  }

  async discardSkills(botId: unknown, names: unknown): Promise<void> {
    const bot = this.bot(botId);
    const list = await this.pendingSkills(bot.id);
    await this.ctx.writeJson(pendingFile(bot.id), names === null ? [] : Array.isArray(names) ? list.filter((skill) => !names.includes(skill.name)) : list);
    this.ctx.emit("skills-changed", { botId: bot.id });
  }

  async forgetBot(botId: string): Promise<void> {
    await rm(join(this.ctx.dataDir, pendingFile(botId)), { force: true });
  }

  async transcript(chat: CrewChat): Promise<{ markdown: string; fileName: string }> {
    const roster = this.ctx.roster();
    const record = chat?.kind === "bot" ? roster.bots.find((bot) => bot.id === chat.id) : chat?.kind === "channel" ? roster.channels.find((channel) => channel.id === chat.id) : undefined;
    if (!record) throw new Error("This bot or channel no longer exists.");
    const turns = await this.app.history(record.conversationId);
    const speakers = chat.kind === "channel" ? this.app.roster.speakers(record.id) : {};
    const lead = "leadId" in record ? record.leadId : record.id;
    const nameOf = (runId: string) => roster.bots.find((bot) => bot.id === (speakers[runId] ?? lead))?.name ?? "Bot";
    return { markdown: renderTranscript(record.name, turns, nameOf), fileName: `${crewAgentName({ name: record.name })}-conversation.md` };
  }

  async saveTranscript(chat: CrewChat): Promise<{ path: string } | null> {
    const { markdown, fileName } = await this.transcript(chat);
    const path = await this.app.dialogs.save({ title: "Export conversation", defaultName: fileName, filters: [{ name: "Markdown", extensions: ["md"] }] });
    if (!path) return null;
    await writeFile(path, markdown, { mode: 0o644 });
    return { path };
  }

  /** How to reach this app from a terminal or an MCP client. */
  control(): ControlInfo {
    const dataDir = dirname(dirname(this.ctx.dataDir));
    const config = { mcpServers: { crew: { command: "exp-code", args: ["crew", "mcp", "--data-dir", dataDir] } } };
    return { running: this.controlRunning, dataDir, cli: `exp-code crew list --data-dir ${JSON.stringify(dataDir)}`, mcpConfig: JSON.stringify(config, null, 2) };
  }
}
