import { t } from "../locales/use-locale.js";

/** The sections of a bot's settings, in order, and the search over them. */
export const settingsSectionIds = ["overview", "identity", "instructions", "model", "skills", "apps", "check", "permissions", "folder", "limits", "every-bot", "manage"] as const;
export type SettingsSectionId = typeof settingsSectionIds[number];

/** What the settings search reads of a section. */
export interface SearchableSection<I extends string> {
  id: I;
  label: string;
  /** Row labels inside the section, matched by search and shown under a matching section. */
  rows: string[];
  /** Other words people search for. */
  keywords: string[];
}

export type SettingsSection = SearchableSection<SettingsSectionId>;

export const settingsSections: readonly SettingsSection[] = [
  { id: "overview", get label() { return t("shellui.settings.section.overview"); }, get rows() { return [t("shellui.settings.row.setupIdeas"), t("shellui.settings.row.setUpWithTheBot"), t("shellui.settings.row.does"), t("shellui.settings.row.canReach"), t("shellui.settings.row.wont"), t("shellui.settings.row.promptPreview"), t("shellui.settings.row.recentChanges")]; }, keywords: ["summary", "setup", "history", "tokens", "bytes"] },
  { id: "identity", get label() { return t("shellui.settings.section.identity"); }, get rows() { return [t("shellui.settings.row.avatar"), t("shellui.settings.row.name"), t("shellui.settings.row.role"), t("shellui.settings.row.color")]; }, keywords: ["picture", "photo", "image", "title", "job", "look"] },
  { id: "instructions", get label() { return t("shellui.settings.section.instructions"); }, get rows() { return [t("shellui.settings.row.standingInstructions"), t("shellui.settings.row.replyStyle"), t("shellui.settings.row.recentInstructionChanges")]; }, keywords: ["soul", "soul.md", "personality", "prompt", "system", "undo", "brief", "detailed", "length"] },
  { id: "model", get label() { return t("shellui.settings.section.model"); }, get rows() { return [t("shellui.settings.row.model"), t("shellui.settings.row.reasoningEffort"), t("shellui.settings.row.backupModels"), t("shellui.settings.row.keepPromptCacheWarm")]; }, keywords: ["thinking", "effort", "fallback", "llm", "cache", "warm"] },
  { id: "skills", get label() { return t("crew.profile.skills"); }, rows: [], keywords: ["abilities", "run", "manage"] },
  { id: "apps", get label() { return t("crew.profile.connectors"); }, rows: [], keywords: ["apps", "connectors", "accounts", "integrations", "tools"] },
  { id: "check", get label() { return t("shellui.settings.section.check"); }, get rows() { return [t("shellui.settings.row.checkBeforeDone"), t("shellui.settings.row.checkedBy")]; }, keywords: ["verify", "review", "checker", "quality"] },
  { id: "permissions", get label() { return t("shellui.settings.section.permissions"); }, get rows() { return [t("shellui.settings.row.toolApproval"), t("shellui.settings.row.chiefOfStaff")]; }, keywords: ["ask", "allow", "approve", "access", "tools", "safety", "coordinator", "lead", "crown"] },
  { id: "folder", get label() { return t("shellui.settings.section.folder"); }, get rows() { return [t("shellui.settings.row.folderForNewThreads")]; }, keywords: ["project", "private", "directory", "workspace", "files"] },
  { id: "limits", get label() { return t("shellui.settings.section.limits"); }, get rows() { return [t("shellui.settings.row.parallelThreads")]; }, keywords: ["concurrency", "queue", "slots", "at once"] },
  { id: "every-bot", get label() { return t("shellui.settings.section.everyBot"); }, get rows() { return [t("shellui.settings.row.rulesForEveryBot")]; }, keywords: ["global", "shared", "all bots"] },
  { id: "manage", get label() { return t("shellui.settings.section.manage"); }, get rows() { return [t("shellui.settings.row.pause"), t("shellui.settings.row.hideFromSidebar"), t("shellui.settings.row.duplicate"), t("shellui.settings.row.archive"), t("shellui.settings.row.delete")]; }, keywords: ["resume", "show", "copy", "remove", "stop"] },
];

export interface SectionMatch<I extends string = SettingsSectionId> { id: I; label: string; rows: string[] }

const words = (query: string) => query.trim().toLowerCase().split(/\s+/).filter(Boolean);

/**
 * Sections whose label, rows or keywords contain every word of `query`, best first: an exact label,
 * then a label containing the query, then the rest in section order. `rows` lists the matching rows.
 */
export function matchSections<I extends string>(query: string, sections: readonly SearchableSection<I>[]): SectionMatch<I>[] {
  const terms = words(query);
  if (!terms.length) return sections.map((section) => ({ id: section.id, label: section.label, rows: [] }));
  const phrase = terms.join(" ");
  const ranked: { match: SectionMatch<I>; rank: number; order: number }[] = [];
  sections.forEach((section, order) => {
    const label = section.label.toLowerCase();
    const haystack = [label, ...section.rows, ...section.keywords].join(" ").toLowerCase();
    if (!terms.every((term) => haystack.includes(term))) return;
    const rows = section.rows.filter((row) => terms.every((term) => row.toLowerCase().includes(term)));
    const rank = label === phrase ? 0 : label.includes(phrase) ? 1 : rows.length ? 2 : 3;
    ranked.push({ match: { id: section.id, label: section.label, rows }, rank, order });
  });
  return ranked.sort((a, b) => a.rank - b.rank || a.order - b.order).map((entry) => entry.match);
}

/** The search over a bot's built-in sections. */
export function matchSettings(query: string, sections: readonly SettingsSection[] = settingsSections): SectionMatch[] {
  return matchSections(query, sections);
}

export function isSettingsSection(value: string | undefined): value is SettingsSectionId {
  return !!value && (settingsSectionIds as readonly string[]).includes(value);
}
