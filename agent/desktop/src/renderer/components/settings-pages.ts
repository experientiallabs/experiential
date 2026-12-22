/**
 * How the settings sheet's sections are laid out in its nav. Without a layout every section is its
 * own entry (the classic sheet). A variant with many sections passes pages: each page stacks a few
 * related sections under one nav entry, and pages sit under group headings. A section no page names
 * still gets its own entry at the end, so nothing a feature registers is ever unreachable.
 * `continues` lists parts drawn as more rows of the part before them, under no heading of their own.
 */
/** `scope`: one short line under the page's title saying where its settings apply ("Saved on this computer"). */
export interface SettingsPageSpec { id: string; label: string; group?: string; scope?: string; parts: readonly string[]; continues?: readonly string[] }
export interface SettingsPage { id: string; label: string; group?: string; scope?: string; parts: string[]; continues: string[]; advanced: boolean }
export interface SettingsSectionInfo { id: string; label: string; advanced: boolean }

export function settingsPages(sections: readonly SettingsSectionInfo[], specs?: readonly SettingsPageSpec[]): SettingsPage[] {
  if (!specs) return sections.map((section) => ({ id: section.id, label: section.label, parts: [section.id], continues: [], advanced: section.advanced }));
  const byId = new Map(sections.map((section) => [section.id, section]));
  const placed = new Set<string>();
  const pages: SettingsPage[] = [];
  for (const spec of specs) {
    const parts = spec.parts.filter((part) => byId.has(part) && !placed.has(part));
    if (!parts.length) continue;
    for (const part of parts) placed.add(part);
    pages.push({ id: spec.id, label: spec.label, ...(spec.group ? { group: spec.group } : {}), ...(spec.scope ? { scope: spec.scope } : {}), parts, continues: (spec.continues ?? []).filter((part) => parts.includes(part)),
      advanced: parts.every((part) => byId.get(part)!.advanced) });
  }
  for (const section of sections) {
    if (!placed.has(section.id)) pages.push({ id: section.id, label: section.label, parts: [section.id], continues: [], advanced: section.advanced });
  }
  return pages;
}

/** The page that shows `id`: a page id, or the id of a section on a page. */
export function pageOf(pages: readonly SettingsPage[], id: string): SettingsPage | undefined {
  return pages.find((page) => page.id === id) ?? pages.find((page) => page.parts.includes(id));
}
