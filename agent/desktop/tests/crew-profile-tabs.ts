import type { Page } from "@playwright/test";

/** Opens a profile tab of the open chat, through the More menu when it does not fit the panel. */
export async function openProfileTab(page: Page, name: string): Promise<void> {
  const tab = page.getByRole("tab", { name, exact: true });
  if (await tab.count()) { await tab.click(); return; }
  await page.getByRole("button", { name: /^More sections/ }).click();
  await page.getByRole("menu", { name: "More sections" }).getByRole("menuitem", { name, exact: true }).click();
}
