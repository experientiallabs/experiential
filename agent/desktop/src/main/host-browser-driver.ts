import type { Browser, ConnectOverCDPOptions, Frame, Locator, Page } from "playwright-core";
import type { HostBrowserAction } from "../../../src/runner/host-browser-protocol.js";

export interface HostBrowserSession {
  act(action: HostBrowserAction, signal: AbortSignal): Promise<string>;
  disconnect(): Promise<void>;
}
/** Browser messages that are safe to include in a local transcript and model request. */
export class BrowserNotice extends Error {}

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
  return chromium.connectOverCDP("chrome", options);
}

export async function connectHostBrowser(onDisconnect: () => void, signal: AbortSignal, connect = connectToChrome): Promise<HostBrowserSession> {
  signal.throwIfAborted();
  const browser = await connect({ noDefaults: true, timeout: 45_000 }).catch(() => {
    throw new BrowserNotice("Could not connect. Keep Chrome running, enable remote debugging as shown in Browser access settings, and allow Chrome's connection prompt.");
  });
  try {
    signal.throwIfAborted();
    const context = browser.contexts()[0];
    if (!context) throw new BrowserNotice("Chrome did not expose its regular profile.");
    // Playwright otherwise answers page dialogs automatically, including unsaved-changes prompts.
    context.on("dialog", () => {});
    const metadata = await browser.newBrowserCDPSession();
    const { defaultBrowserContextId } = await metadata.send("Target.getBrowserContexts");
    if (!defaultBrowserContextId) throw new BrowserNotice("Chrome could not identify the regular profile. Update Chrome and reconnect.");
    const ids = new Map<string, number>();
    let next = 1;
    let current: Page | undefined;
    let currentId: number | undefined;
    let documentRevision = 0;
    let lastReadRevision = -1;
    browser.once("disconnected", onDisconnect);

    const navigated = (frame: Frame) => {
      if (frame === current?.mainFrame()) documentRevision++;
    };
    function useTab(page: Page, id: number) {
      current?.off("framenavigated", navigated);
      current = page;
      currentId = id;
      documentRevision++;
      page.on("framenavigated", navigated);
    }
    function tabNumber(targetId: string): number {
      const known = ids.get(targetId);
      if (known !== undefined) return known;
      const id = next++;
      ids.set(targetId, id);
      return id;
    }

    async function existingTabs() {
      const { targetInfos } = await metadata.send("Target.getTargets");
      const eligible = targetInfos.filter((t) => t.type === "page" && !t.subtype && t.browserContextId === defaultBrowserContextId && (webAddress(t.url) || isNewTab(t.url)));
      const present = new Set(eligible.map((t) => t.targetId));
      for (const id of ids.keys()) if (!present.has(id)) ids.delete(id);
      return eligible.map((target) => ({ id: tabNumber(target.targetId), target }));
    }

    const matchesTarget = async (page: Page, targetId: string): Promise<boolean> => {
      // The user can close another candidate, including a same-URL tab, while Chrome identifies it.
      const session = await context.newCDPSession(page).catch(() => undefined);
      if (!session) return false;
      try {
        const info = await session.send("Target.getTargetInfo").catch(() => undefined);
        return info?.targetInfo.targetId === targetId && info.targetInfo.browserContextId === defaultBrowserContextId;
      } finally { await session.detach().catch(() => {}); }
    };
    const selectTab = async (id: number, signal: AbortSignal): Promise<Page> => {
      const match = (await existingTabs()).find((tab) => tab.id === id);
      if (match) {
        // Multiple tabs can have the same URL. Match Chrome's target identity before acting.
        for (const page of context.pages().filter((p) => p.url() === match.target.url)) {
          signal.throwIfAborted();
          if (await matchesTarget(page, match.target.targetId)) return page;
        }
      }
      throw new BrowserNotice("That tab is no longer available. List the tabs again.");
    };

    const openTab = async (url: string | undefined, signal: AbortSignal): Promise<Page> => {
      signal.throwIfAborted();
      const waiting = new AbortController();
      // A user can open another tab during creation, including one at the same URL.
      const created = metadata.send("Target.createTarget", { url: url ?? "about:blank", background: true, browserContextId: defaultBrowserContextId });
      try {
        const [{ targetId }, page] = await Promise.all([created, context.waitForEvent("page", {
          predicate: async (candidate) => matchesTarget(candidate, (await created).targetId),
          signal: AbortSignal.any([signal, waiting.signal]), timeout: 15_000,
        })]);
        signal.throwIfAborted();
        useTab(page, tabNumber(targetId));
        if (url) await page.waitForURL((address) => !!webAddress(address.href), { waitUntil: "domcontentloaded", signal, timeout: 20_000 });
        return page;
      } catch (error) {
        signal.throwIfAborted();
        if (await created.catch(() => undefined)) throw new BrowserNotice("Chrome opened the tab. Use list_tabs to find it before trying again.");
        throw error;
      } finally { waiting.abort(); }
    };

    signal.throwIfAborted();
    return {
      // Playwright disconnects a connected Browser. This client never creates browser contexts.
      disconnect: () => browser.close(),
      async act(action, signal) {
        signal.throwIfAborted();
        if (action.action === "list_tabs") {
          const tabs = await existingTabs();
          signal.throwIfAborted();
          if (!tabs.length) return "No shareable web tabs are open in this Chrome profile.";
          const offset = action.offset ?? 0;
          const lines = tabs.slice(offset, offset + 30).map(({ id, target }) => {
            const label = "Tab " + id + (currentId === id ? " (selected)" : "");
            if (isNewTab(target.url)) return label + ": New tab";
            const address = new URL(target.url);
            const title = target.title.trim();
            const displayTitle = title === target.url || title === target.url.slice(address.protocol.length + 2)
              ? "" : title.replace(/[\p{Cc}\p{Cf}]/gu, " ").slice(0, 160);
            return label + ": " + address.origin + (displayTitle ? " | " + displayTitle : "");
          });
          if (offset + 30 < tabs.length) lines.push("More tabs are available. Call list_tabs with offset " + (offset + 30) + ".");
          return lines.join("\n") || "End of the tab list.";
        }
        if (action.action === "switch_tab") {
          const selected = await selectTab(action.tab, signal);
          signal.throwIfAborted();
          useTab(selected, action.tab);
        } else if (action.action === "new_tab") {
          await openTab(action.url, signal);
        }
        let page = current;
        if (!page || page.isClosed()) throw new BrowserNotice("Choose an existing web tab using list_tabs and switch_tab.");
        if (isNewTab(page.url())) {
          if (action.action === "read" || action.action === "switch_tab" || action.action === "new_tab") {
            return "Tab " + currentId + " is a new tab. You or the user can navigate it to a web page.";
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
        if (revision !== documentRevision || !webAddress(page.url())) throw new BrowserNotice("The shared tab changed. Read it again.");
        lastReadRevision = revision;
        return "Tab " + currentId + ": " + new URL(page.url()).origin + "\n\n" + pageOutline(snapshot);
      },
    };
  } catch (error) {
    await browser.close().catch(() => {});
    throw error;
  }
}
