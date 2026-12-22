import type { Browser, ConnectOverCDPOptions, Frame, Locator, Page } from "playwright-core";
import { chromeProfileEndpoint } from "./chrome-profile.js";
import type { HostBrowserAction } from "../../../src/runner/host-browser-protocol.js";

export interface HostBrowserSession {
  act(action: HostBrowserAction, signal: AbortSignal): Promise<string>;
  /** The tabs shared with this chat now: their address's site and title, for the app's list. */
  tabs?(): Promise<{ site: string; title: string }[]>;
  disconnect(): Promise<void>;
}
/** Browser messages that are safe to include in a local transcript and model request. */
export class BrowserNotice extends Error {}
/** The most tabs a bot keeps open in the user's own Chrome at once. */
export const MAX_OPENED_TABS = 8;

function webAddress(address: string): URL | undefined {
  const url = URL.parse(address);
  if (url && (url.protocol === "https:" || url.protocol === "http:") && !url.username && !url.password) return url;
}

// Chrome's start pages can be picked for navigation. Their contents are never inspected.
function isNewTab(address: string): boolean {
  return address === "about:blank" || address === "chrome://newtab/" || address === "chrome://new-tab-page/";
}

// An accessibility snapshot includes the current value of password fields and other editors.
// Keep control names and refs for interaction, and share only non-editable page text.
const editableRoles = new Set(["textbox", "searchbox", "combobox", "spinbutton"]);
function pageOutline(tree: unknown): string {
  const lines: string[] = [];
  let remaining = 16_000;
  function add(text: string, depth: number) {
    if (!text || remaining <= 0) return;
    const line = ("  ".repeat(depth) + text.replace(/\s+/g, " ").trim()).slice(0, remaining);
    lines.push(line);
    remaining -= line.length + 1;
  }
  function visit(value: unknown, depth: number) {
    if (remaining <= 0 || depth > 26) return;
    if (typeof value === "string") { add(value, depth); return; }
    if (Array.isArray(value)) {
      for (const child of value) { if (remaining <= 0) break; visit(child, depth); }
      return;
    }
    if (!value || typeof value !== "object") return;
    const node = value as Record<string, unknown>;
    if (typeof node.role !== "string") return;
    const label = [node.ref, node.role, node.name, ...["checked", "selected", "disabled", "expanded"].filter((key) => node[key] === true)]
      .filter((part) => typeof part === "string" && part).join(" ");
    add(label, depth);
    if (editableRoles.has(node.role)) return;
    if (typeof node.text === "string") add(node.text, depth + 1);
    visit(node.children, depth + 1);
  }
  visit(tree, 0);
  return lines.join("\n");
}

/** Resolve a link that asks the browser to open another tab. */
async function linkDestination(target: Locator, signal: AbortSignal): Promise<string | undefined> {
  const link = await target.evaluate((element) => {
    const anchor = element.closest("a[href], area[href]");
    if (!anchor) return null;
    const name = anchor.getAttribute("target") || anchor.ownerDocument.querySelector("base[target]")?.getAttribute("target") || "_self";
    return { url: new URL(anchor.getAttribute("href")!, anchor.baseURI).href, target: name.toLowerCase(), download: anchor.hasAttribute("download") };
  }, undefined, { timeout: 7000, signal });
  if (!link) return;
  if (!webAddress(link.url) || link.download) throw new BrowserNotice("Choose an HTTP or HTTPS page link.");
  if (!["_self", "_top", "_parent"].includes(link.target)) return link.url;
}

async function clickTabElement(page: Page, target: Locator, signal: AbortSignal): Promise<void> {
  const options = { timeout: 7000, signal };
  if (!await page.evaluate(() => document.hidden)) {
    await target.click(options);
    return;
  }
  // Hidden tabs suspend animation frames. Address the named element without waiting for a paint or activating the tab.
  if (!await target.isVisible() || !await target.isEnabled()) throw new BrowserNotice("That control is unavailable. Read the tab again.");
  signal.throwIfAborted();
  await target.evaluate((element) => {
    if (element instanceof HTMLElement) element.click();
    else element.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true, composed: true }));
  }, undefined, options);
}

async function connectToChrome(options: ConnectOverCDPOptions): Promise<Browser> {
  const { chromium } = await import("playwright-core");
  return chromium.connectOverCDP(await chromeProfileEndpoint(), options);
}

export async function connectHostBrowser(onDisconnect: () => void, signal: AbortSignal, title: string, connect = connectToChrome): Promise<HostBrowserSession> {
  signal.throwIfAborted();
  const groupTitle = [...title.replace(/[\p{Cc}\p{Cf}]/gu, " ").replace(/\s+/g, " ").trim()].slice(0, 64).join("") || "exp-code";
  const browser = await connect({
    noDefaults: true, timeout: 90_000,
    headers: {
      "x-playwright-extension-client-name": "exp-code",
      "x-playwright-extension-tab-group-title": groupTitle,
      "x-playwright-extension-background": "true",
    },
  }).catch(() => {
    throw new BrowserNotice("Could not connect. Open the Chrome profile with the Playwright Extension installed, then allow the connection in Chrome.");
  });
  try {
    signal.throwIfAborted();
    const [groupContext] = browser.contexts();
    if (!groupContext) throw new BrowserNotice("Chrome did not share a tab group.");
    const context = groupContext;
    // A person decides how to answer dialogs on shared pages, including unsaved-changes prompts.
    context.on("dialog", () => {});
    browser.once("disconnected", onDisconnect);
    const ids = new WeakMap<Page, number>();
    let next = 1;
    let current: Page | undefined;
    let documentRevision = 0;
    let lastReadRevision = -1;

    const navigated = (frame: Frame) => {
      if (frame === current?.mainFrame()) documentRevision++;
    };
    function useTab(page: Page) {
      current?.off("framenavigated", navigated);
      current = page;
      documentRevision++;
      page.on("framenavigated", navigated);
    }
    function tabNumber(page: Page): number {
      const id = ids.get(page) ?? next++;
      ids.set(page, id);
      return id;
    }
    // The extension attaches and detaches pages as the user moves tabs between Chrome groups.
    function sharedPages(): Page[] {
      return context.pages().filter((page) => !page.isClosed() && (webAddress(page.url()) || isNewTab(page.url())));
    }
    function isShared(page: Page): boolean {
      return !page.isClosed() && context.pages().includes(page);
    }
    async function listTabs(offset: number, signal: AbortSignal): Promise<string> {
      const pages = sharedPages();
      if (!pages.length) return "This chat's Chrome group is empty. The user can drag a tab into it, or you can use new_tab.";
      const lines = await Promise.all(pages.slice(offset, offset + 30).map(async (page) => {
        const url = page.url();
        const label = "Tab " + tabNumber(page) + (current === page ? " (selected)" : "");
        if (isNewTab(url)) return label + ": New tab";
        const address = new URL(url);
        const title = (await page.title().catch(() => "")).trim();
        if (!isShared(page) || page.url() !== url) return;
        const displayTitle = title === url || title === url.slice(address.protocol.length + 2)
          ? "" : title.replace(/[\p{Cc}\p{Cf}]/gu, " ").slice(0, 160);
        return label + ": " + address.origin + (displayTitle ? " | " + displayTitle : "");
      }));
      signal.throwIfAborted();
      if (offset + 30 < pages.length) lines.push("More shared tabs are available. Call list_tabs with offset " + (offset + 30) + ".");
      return lines.filter(Boolean).join("\n") || "End of the shared tab list.";
    }
    /** Tabs the bot opened in the user's Chrome (at most MAX_OPENED_TABS stay open at once). */
    const opened = new Set<Page>();
    async function openTab(url: string | undefined, signal: AbortSignal): Promise<Page> {
      signal.throwIfAborted();
      for (const page of opened) if (page.isClosed()) opened.delete(page);
      if (opened.size >= MAX_OPENED_TABS) throw new BrowserNotice(`You already opened ${MAX_OPENED_TABS} tabs in the user's Chrome, the most at once. Use switch_tab to reuse one, or ask the user to close some.`);
      const page = await context.newPage();
      opened.add(page);
      signal.throwIfAborted();
      useTab(page);
      if (url) {
        await page.goto(url, { waitUntil: "domcontentloaded", timeout: 20_000, signal }).catch(() => {
          throw new BrowserNotice("Chrome opened a tab in this chat's group. List the group's tabs before trying again.");
        });
      }
      return page;
    }

    return {
      disconnect: () => browser.close(),
      async tabs() {
        return Promise.all(sharedPages().map(async (page) => {
          const url = page.url();
          return { site: isNewTab(url) ? "" : new URL(url).host, title: (await page.title().catch(() => "")).replace(/[\p{Cc}\p{Cf}]/gu, " ").trim().slice(0, 160) };
        }));
      },
      async act(action, signal) {
        signal.throwIfAborted();
        if (action.action === "list_tabs") return listTabs(action.offset ?? 0, signal);
        if (action.action === "switch_tab") {
          const selected = sharedPages().find((page) => ids.get(page) === action.tab);
          if (!selected) throw new BrowserNotice("That tab is no longer shared with this chat. List the group again.");
          useTab(selected);
        } else if (action.action === "new_tab") {
          await openTab(action.url, signal);
        }
        let page = current;
        if (!page || !isShared(page)) throw new BrowserNotice("Choose a tab in this chat's Chrome group using list_tabs and switch_tab.");
        if (isNewTab(page.url())) {
          if (action.action === "read" || action.action === "switch_tab" || action.action === "new_tab") {
            return "Tab " + tabNumber(page) + " is a new tab. You or the user can navigate it to a web page.";
          }
          if (action.action !== "navigate") throw new BrowserNotice("Navigate this new tab to a web page first.");
        } else if (!webAddress(page.url())) {
          throw new BrowserNotice("Choose a shareable web tab using list_tabs and switch_tab.");
        }
        if ((action.action === "click" || action.action === "fill" || action.action === "press") && lastReadRevision !== documentRevision) {
          throw new BrowserNotice("The shared tab navigated. Read it again before using element references.");
        }
        const navigation = { waitUntil: "domcontentloaded" as const, timeout: 20_000, signal };
        const input = { timeout: 7000, signal };
        if (action.action === "navigate") {
          await page.goto(action.url, navigation);
        } else if (action.action === "back") {
          // History can restore a live document from Chrome’s back-forward cache without firing DOMContentLoaded.
          await page.goBack({ ...navigation, waitUntil: "commit" });
        } else if (action.action === "click" || action.action === "press") {
          const target = page.getByRef(action.ref);
          const link = action.action === "click" || action.key === "Enter" ? await linkDestination(target, signal) : undefined;
          signal.throwIfAborted();
          if (link) page = await openTab(link, signal);
          else if (action.action === "click") await clickTabElement(page, target, signal);
          else await target.press(action.key, input);
        } else if (action.action === "fill") {
          const target = page.getByRef(action.ref);
          if (await target.evaluate((element) => element.matches('input[type="password"],input[type="file"],[autocomplete~="one-time-code"],[autocomplete~="current-password"],[autocomplete~="new-password"],[autocomplete*="cc-"]'), undefined, input)) {
            throw new BrowserNotice("Ask the user to enter this field directly in the browser.");
          }
          await target.fill(action.text, input);
        }
        signal.throwIfAborted();
        if (!webAddress(page.url())) throw new BrowserNotice("This tab no longer shows a shareable web page.");
        const revision = documentRevision;
        const snapshot = await page.ariaSnapshotJSON({ mode: "ai", depth: 24, timeout: 7000, signal });
        signal.throwIfAborted();
        if (!isShared(page) || revision !== documentRevision || !webAddress(page.url())) throw new BrowserNotice("The shared tab changed. Read it again.");
        lastReadRevision = revision;
        return "Tab " + tabNumber(page) + ": " + new URL(page.url()).origin + "\n\n" + pageOutline(snapshot);
      },
    };
  } catch (error) {
    await browser.close().catch(() => {});
    throw error;
  }
}
