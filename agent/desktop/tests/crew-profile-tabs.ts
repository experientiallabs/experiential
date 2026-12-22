import type { Page } from "@playwright/test";

/** Leaves an open bot's or channel's settings for its panel, if they are showing. */
async function closeSettings(page: Page): Promise<void> {
  const settings = page.locator("aside.crew-settings");
  // One back control, one level up: a page leads to the list, the list closes the settings.
  for (let step = 0; step < 2 && await settings.count(); step++) await settings.locator(".crew-settings-back, .crew-settings-page-back").first().click();
}

/**
 * Opens a tab of the open chat's right-hand panel (Activity, Threads, Files; Screen or Browser while
 * live), through the More menu when it does not fit. Leaves the chat's settings first. A live view
 * that is not live yet (Screen before the bot has a computer) opens as its settings section.
 */
export async function openProfileTab(page: Page, name: string): Promise<void> {
  await closeSettings(page);
  const tab = page.locator(".crew-bp-tabs").getByRole("tab", { name, exact: true });
  // A live tab (Browser, Screen) appears a moment after the feature starts; give it that moment before looking elsewhere.
  await tab.waitFor({ timeout: 2_000 }).catch(() => {});
  if (await tab.count()) { await tab.click(); return; }
  // ui/Tabs: the visible More button (the measuring copy has tabindex -1) opens "More: <strip label>".
  const more = page.locator(".crew-bp-tabs .ui-tabs > .ui-tab-more:not([tabindex='-1'])");
  if (await more.count()) {
    await more.first().click();
    const item = page.getByRole("menu", { name: /^More:/ }).getByRole("menuitem", { name, exact: true });
    if (await item.count()) { await item.click(); return; }
    await page.keyboard.press("Escape");
  }
  await openSettingsSection(page, name);
}

/** Opens the open chat's settings (the panel's gear) and, when named, the page of one section of them (Voice, Memory, Room, ...), through the settings search. */
async function openSettingsSection(page: Page, section?: string): Promise<void> {
  const settings = page.locator("aside.crew-settings");
  if (!await settings.count()) {
    await page.locator(".crew-bp-corner").getByRole("button", { name: "Settings", exact: true }).click();
  }
  if (!section) return;
  if (await settings.getByRole("region", { name: section, exact: true }).count()) return;
  // An open page leads back to the list (and its search) through its title.
  const back = settings.locator(".crew-settings-page-back");
  if (await back.count()) await back.click();
  const search = settings.getByRole("combobox", { name: "Search settings" });
  await search.fill(section);
  await search.press("Enter");
  await settings.getByRole("region", { name: section, exact: true }).waitFor();
}

/** The open bot's settings, at a section ("Overview", "Voice", "Tools", "Skills", "Memory", "Connectors", "API", "Sharing", "Usage", ...). */
export const openBotSettings = openSettingsSection;
/** The open channel's settings, at a section ("Instructions", "Room", "Folder", "Skills", "Memory", "Usage", ...). */
export const openChannelSettings = openSettingsSection;

/** Opens a work view of the open bot or channel (Board, Automations, Workflows, Data, Pages, Files) from the panel's "..." menu. */
export async function openWorkView(page: Page, name: string): Promise<void> {
  await closeSettings(page);
  await page.locator(".crew-bp-corner").getByRole("button", { name: "More", exact: true }).click();
  await page.getByRole("menuitem", { name, exact: true }).click();
}
