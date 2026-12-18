import type { ConnectorStatus, SkillDraft, SkillSummary } from "../../shared.js";
import type { CustomServerSpec } from "../../connector-spec.js";
import { AI_APP_NAMES, AI_APP_ORDER, findSkills, findTools, type AiApp, type Machine } from "./ai-apps.js";

/** What finding shows: names and where, never a file's contents or an env or header value. */
export type FoundState = "new" | "present" | "conflict";
export interface AppFindings {
  app: AiApp;
  label: string;
  skills: { name: string; description: string; state: FoundState; leftOut: number }[];
  tools: { name: string; where: string; state: FoundState; needsValues: number }[];
}
export interface ImportChoice { skills: string[]; tools: string[] }
export interface ImportResult {
  skillsAdded: string[];
  toolsAdded: string[];
  /** Name and reason, for each one that was chosen and not added. */
  skipped: { name: string; reason: string }[];
  filesLeftOut: number;
}

export interface ImportHost {
  appSkills: { list(): Promise<SkillSummary[]>; read(name: string): Promise<SkillDraft>; add(draft: SkillDraft): Promise<void> };
  connectors(): Promise<ConnectorStatus[]>;
  addCustomServer(spec: CustomServerSpec, options: { enabled: boolean }): Promise<{ id: string }>;
}

async function skillState(host: ImportHost, names: Set<string>, draft: SkillDraft): Promise<FoundState> {
  if (!names.has(draft.name)) return "new";
  const current = await host.appSkills.read(draft.name).catch(() => null);
  return current && current.instructions.trim() === draft.instructions.trim() ? "present" : "conflict";
}

function toolState(connectors: readonly ConnectorStatus[], name: string, url: string | undefined): FoundState {
  if (url && connectors.some((connector) => connector.url === url)) return "present";
  return connectors.some((connector) => connector.name.toLowerCase() === name.toLowerCase()) ? "conflict" : "new";
}

/** Everything found, grouped by app, each marked new, already here, or named like something different here. */
export async function detectAiApps(machine: Machine, host: ImportHost): Promise<AppFindings[]> {
  const [skills, tools, library, connectors] = await Promise.all([findSkills(machine), findTools(machine), host.appSkills.list(), host.connectors()]);
  const names = new Set(library.map((skill) => skill.name));
  const groups = new Map<AiApp, AppFindings>(AI_APP_ORDER.map((app) => [app, { app, label: AI_APP_NAMES[app], skills: [], tools: [] }]));
  for (const skill of skills) groups.get(skill.app)!.skills.push({ name: skill.name, description: skill.description, state: await skillState(host, names, skill.draft), leftOut: skill.leftOut });
  for (const tool of tools) groups.get(tool.app)!.tools.push({ name: tool.name, where: tool.where, state: toolState(connectors, tool.name, tool.spec.url), needsValues: tool.missing.length });
  return [...groups.values()].filter((group) => group.skills.length || group.tools.length);
}

const REASONS: Record<Exclude<FoundState, "new">, string> = { present: "Already here.", conflict: "Something different here has this name." };

/** Copies the chosen skills into the app's library and adds the chosen servers as switched-off connectors. */
export async function importAiApps(machine: Machine, host: ImportHost, choice: ImportChoice): Promise<ImportResult> {
  const wantSkills = new Set(choice.skills);
  const wantTools = new Set(choice.tools);
  const result: ImportResult = { skillsAdded: [], toolsAdded: [], skipped: [], filesLeftOut: 0 };
  const names = new Set((await host.appSkills.list()).map((skill) => skill.name));
  for (const skill of (await findSkills(machine)).filter((entry) => wantSkills.has(entry.name))) {
    const state = await skillState(host, names, skill.draft);
    if (state !== "new") { result.skipped.push({ name: skill.name, reason: REASONS[state] }); continue; }
    try { await host.appSkills.add(skill.draft); result.skillsAdded.push(skill.name); result.filesLeftOut += skill.leftOut; names.add(skill.name); }
    catch (error) { result.skipped.push({ name: skill.name, reason: (error as Error).message }); }
  }
  const connectors = await host.connectors();
  for (const tool of (await findTools(machine)).filter((entry) => wantTools.has(entry.name))) {
    const state = toolState(connectors, tool.name, tool.spec.url);
    if (state !== "new") { result.skipped.push({ name: tool.name, reason: REASONS[state] }); continue; }
    try { await host.addCustomServer(tool.spec, { enabled: false }); result.toolsAdded.push(tool.name); }
    catch (error) { result.skipped.push({ name: tool.name, reason: (error as Error).message }); }
  }
  for (const name of [...wantSkills, ...wantTools]) {
    if (![...result.skillsAdded, ...result.toolsAdded].includes(name) && !result.skipped.some((entry) => entry.name === name)) result.skipped.push({ name, reason: "No longer found on this computer." });
  }
  return result;
}
