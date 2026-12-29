/**
 * How the settings sheet's sections are laid out in its nav: every section is its own page. `parts`
 * are the sections a page draws and `continues` the parts drawn as more rows of the part before them.
 */
export interface SettingsPage<Id extends string = string> { id: Id; label: string; group?: string; parts: Id[]; continues: Id[]; advanced: boolean }
export interface SettingsSectionInfo<Id extends string = string> { id: Id; label: string; advanced: boolean }

export function settingsPages<Id extends string>(sections: readonly SettingsSectionInfo<Id>[]): SettingsPage<Id>[] {
  return sections.map((section) => ({ id: section.id, label: section.label, parts: [section.id], continues: [], advanced: section.advanced }));
}

/** The page that shows `id`: a page id, or the id of a section on a page. */
export function pageOf<Id extends string>(pages: readonly SettingsPage<Id>[], id: Id): SettingsPage<Id> | undefined {
  return pages.find((page) => page.id === id) ?? pages.find((page) => page.parts.includes(id));
}
