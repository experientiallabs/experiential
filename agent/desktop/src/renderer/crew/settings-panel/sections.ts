/** The sections of a bot's settings, in order, and the search over them. */
export const settingsSectionIds = ["overview", "identity", "instructions", "model", "check", "permissions", "folder", "limits", "every-bot", "manage"] as const;
export type SettingsSectionId = typeof settingsSectionIds[number];

export interface SettingsSection {
  id: SettingsSectionId;
  label: string;
  /** Row labels inside the section, matched by search and shown under a matching section. */
  rows: string[];
  /** Other words people search for. */
  keywords: string[];
}

export const settingsSections: readonly SettingsSection[] = [
  { id: "overview", label: "Overview", rows: ["Setup ideas", "Set up with the bot", "Does", "Can reach", "Won't", "Prompt preview", "Recent changes"], keywords: ["summary", "setup", "history", "tokens", "bytes"] },
  { id: "identity", label: "Identity", rows: ["Avatar", "Name", "Role", "Color"], keywords: ["picture", "photo", "image", "title", "job", "look"] },
  { id: "instructions", label: "Instructions", rows: ["Standing instructions", "Reply style", "Recent instruction changes"], keywords: ["soul", "soul.md", "personality", "prompt", "system", "undo", "brief", "detailed", "length"] },
  { id: "model", label: "Model", rows: ["Model", "Reasoning effort", "Backup models", "Keep prompt cache warm"], keywords: ["thinking", "effort", "fallback", "llm", "cache", "warm"] },
  { id: "check", label: "Check before done", rows: ["Check before done", "Checked by"], keywords: ["verify", "review", "checker", "quality"] },
  { id: "permissions", label: "Permissions", rows: ["Tool approval", "Chief of Staff"], keywords: ["ask", "allow", "approve", "access", "tools", "safety", "coordinator", "lead", "crown"] },
  { id: "folder", label: "Working folder", rows: ["Folder for new threads"], keywords: ["project", "private", "directory", "workspace", "files"] },
  { id: "limits", label: "Limits", rows: ["Parallel threads"], keywords: ["concurrency", "queue", "slots", "at once"] },
  { id: "every-bot", label: "Rules for every bot", rows: ["Rules for every bot"], keywords: ["global", "shared", "all bots"] },
  { id: "manage", label: "Manage", rows: ["Pause", "Hide from sidebar", "Duplicate", "Archive", "Delete"], keywords: ["resume", "show", "copy", "remove", "stop"] },
];

export interface SectionMatch { id: SettingsSectionId; label: string; rows: string[] }

const words = (query: string) => query.trim().toLowerCase().split(/\s+/).filter(Boolean);

/**
 * Sections whose label, rows or keywords contain every word of `query`, best first: an exact label,
 * then a label containing the query, then the rest in section order. `rows` lists the matching rows.
 */
export function matchSettings(query: string, sections: readonly SettingsSection[] = settingsSections): SectionMatch[] {
  const terms = words(query);
  if (!terms.length) return sections.map((section) => ({ id: section.id, label: section.label, rows: [] }));
  const phrase = terms.join(" ");
  const ranked: { match: SectionMatch; rank: number; order: number }[] = [];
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

export function isSettingsSection(value: string | undefined): value is SettingsSectionId {
  return !!value && (settingsSectionIds as readonly string[]).includes(value);
}
