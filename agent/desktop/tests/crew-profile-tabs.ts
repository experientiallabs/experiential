import type { Page } from "@playwright/test";

const settingsOf = (page: Page) => page.locator("aside.crew-settings");

/** Leaves an open bot's or channel's settings for its panel, if they are showing. Waits for each step to land. */
async function closeSettings(page: Page): Promise<void> {
  const settings = settingsOf(page);
  // One back control, one level up: a page leads to the list, the list closes the settings.
  for (let step = 0; step < 3 && await settings.count(); step++) {
    const onPage = await settings.locator(".crew-settings-page-back").count() > 0;
    await settings.locator(".crew-settings-back, .crew-settings-page-back").first().click();
    if (onPage) await settings.locator(".crew-settings-page-back").waitFor({ state: "detached" });
    else await settings.waitFor({ state: "detached" });
  }
}

/**
 * Opens a tab of the open chat's right-hand panel (Activity, Threads, Files; Screen or Browser while
 * live), through the More menu when it does not fit. Leaves the chat's settings first. A live view
 * that is not live yet (Screen before the bot has a computer) opens as its settings section.
 */
export async function openProfileTab(page: Page, name: string): Promise<void> {
  await closeSettings(page);
  // The panel's tab strip draws a moment after the settings close; it is read once it is there.
  await page.locator(".crew-bp-tabs").first().waitFor({ timeout: 5_000 }).catch(() => {});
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

/**
 * Opens the open chat's settings (the panel's gear) and, when named, the page of one section of them
 * (Voice, Memory, Room, ...), through the settings search: the matching row is clicked by its title,
 * and the wait is for the section itself, so a live panel of the same name inside settings never
 * counts and a slow list under load is waited for rather than raced.
 */
async function openSettingsSection(page: Page, section?: string): Promise<void> {
  const settings = settingsOf(page);
  if (!await settings.count()) await page.locator(".crew-bp-corner").getByRole("button", { name: "Settings", exact: true }).click();
  await settings.waitFor();
  if (!section) return;
  if (await settingsSection(page, section).count()) return;
  // An open page leads back to the list (and its search) through its title.
  const back = settings.locator(".crew-settings-page-back");
  if (await back.count()) { await back.click(); await back.waitFor({ state: "detached" }); }
  const search = settings.getByRole("combobox", { name: "Search settings" });
  // Under load the field can be redrawn while it is typed into: type again until the matches show.
  for (let attempt = 0; ; attempt++) {
    await search.fill(section);
    try { await settings.getByRole("option").first().waitFor({ timeout: 5_000 }); break; } catch (error) { if (attempt === 3) throw error; await search.fill(""); }
  }
  // The row titled with the section when there is one; else the first match (a section found by one of its rows).
  const title = new RegExp(`^${section.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`);
  const titled = settings.getByRole("option").filter({ has: page.locator(".crew-settings-section-title", { hasText: title }) }).first();
  if (await titled.count()) await titled.locator("button").click();
  else await search.press("Enter");
  await settingsSection(page, section).waitFor();
}

/** The opened section: its own part of the page, else the first region of that name in settings. */
function settingsSection(page: Page, section: string) {
  const name = section.replace(/"/g, '\\"');
  return settingsOf(page).locator(`section.crew-settings-part[aria-label="${name}"], [aria-label="${name}"]`).first();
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
