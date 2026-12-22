import type { Browser } from "playwright-core";
import { expect, it } from "vitest";
import { connectHostBrowser, MAX_OPENED_TABS } from "./host-browser-driver.js";

/** A shared Chrome group whose new tabs stay blank. */
function fakeChrome() {
  const pages: { url(): string; isClosed(): boolean; on(): void; off(): void; mainFrame(): unknown; closed: boolean }[] = [];
  const context = {
    pages: () => pages.filter((page) => !page.closed),
    on: () => {},
    newPage: async () => { const page = { closed: false, url: () => "about:blank", isClosed() { return this.closed; }, on: () => {}, off: () => {}, mainFrame: () => ({}) }; pages.push(page); return page; },
  };
  const browser = { contexts: () => [context], once: () => {}, close: async () => {} } as unknown as Browser;
  return { browser, pages };
}

it("opens at most eight tabs of its own in the user's Chrome, and again once one is closed", async () => {
  const chrome = fakeChrome();
  const session = await connectHostBrowser(() => {}, new AbortController().signal, "Nova", async () => chrome.browser);
  const signal = new AbortController().signal;
  for (let index = 0; index < MAX_OPENED_TABS; index++) expect(await session.act({ action: "new_tab" }, signal)).toMatch(/is a new tab/);
  await expect(session.act({ action: "new_tab" }, signal)).rejects.toThrow(/already opened 8 tabs/);
  chrome.pages[0]!.closed = true;
  expect(await session.act({ action: "new_tab" }, signal)).toMatch(/is a new tab/);
});
