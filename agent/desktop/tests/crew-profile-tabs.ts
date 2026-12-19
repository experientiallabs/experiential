import type { Page } from "@playwright/test";

/** Opens a profile tab of the open chat, through the More menu when it does not fit the panel. */
export async function openProfileTab(page: Page, name: string): Promise<void> {
  const tab = page.getByRole("tab", { name, exact: true });
  if (await tab.count()) { await tab.click(); return; }
  // ui/Tabs: the visible More button (the measuring copy has tabindex -1) opens "More: <strip label>".
  await page.locator(".ui-tabs > .ui-tab-more:not([tabindex='-1'])").first().click();
  await page.getByRole("menu", { name: /^More:/ }).getByRole("menuitem", { name, exact: true }).click();
}
