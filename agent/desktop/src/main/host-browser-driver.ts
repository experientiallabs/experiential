import { constants } from "node:fs";
import { access } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import type { Browser, Locator, Page } from "playwright-core";
import type { HostBrowserAction } from "../../../src/runner/host-browser-protocol.js";

export interface HostBrowserWindow {
  act(action: HostBrowserAction, signal: AbortSignal): Promise<string>;
  close(): Promise<void>;
}
/** Browser messages that are safe to include in a local transcript and model request. */
export class BrowserNotice extends Error {}

async function installedBrowser(): Promise<string> {
  const apps = ["Google Chrome", "Chromium", "Microsoft Edge", "Brave Browser"];
  const candidates = process.platform === "darwin"
    ? ["/Applications", join(homedir(), "Applications")].flatMap((root) =>
      apps.map((name) => join(root, name + ".app", "Contents", "MacOS", name)))
    : ["/usr/bin/google-chrome-stable", "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
      "/usr/bin/microsoft-edge", "/usr/bin/brave-browser", "/snap/bin/chromium"];
  for (const path of candidates) {
    try { await access(path, constants.X_OK); return path; } catch { /* Try the next installed browser. */ }
  }
  throw new BrowserNotice("Install Chrome, Chromium, Edge, or Brave to use browser access.");
}

function webPage(page: Page): boolean { return /^https?:\/\//i.test(page.url()); }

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

function tabAddress(page: Page): string {
  if (!webPage(page)) return "Browser page";
  const url = new URL(page.url());
  return (url.origin + url.pathname).slice(0, 512);
}

async function checkLink(target: Locator): Promise<void> {
  const webLink = await target.evaluate((element) => {
    const link = element.closest("a[href], area[href]");
    if (!link) return true;
    const url = new URL(link.getAttribute("href")!, link.baseURI);
    return (url.protocol === "https:" || url.protocol === "http:") && !url.username && !url.password;
  });
  if (!webLink) throw new BrowserNotice("Choose an HTTP or HTTPS link.");
}

/** Own only the pages of this fresh browser context. No personal profile or debugging port is shared. */
export async function createBrowserWindow(browser: Browser, onClose: () => void): Promise<HostBrowserWindow> {
  const context = await browser.newContext({ viewport: null, acceptDownloads: false, serviceWorkers: "block" });
  context.setDefaultTimeout(7000);
  context.setDefaultNavigationTimeout(20_000);
  const tabs = new Map<number, Page>();
  let current: Page | undefined;
  let next = 1;
  browser.once("disconnected", onClose);
  context.on("page", (page) => {
    const tab = next++;
    tabs.set(tab, page);
    current = page;
    page.on("close", () => {
      tabs.delete(tab);
      if (current === page) current = [...tabs.values()].at(-1);
      if (!current) void browser.close().catch(() => {});
    });
  });
  await context.newPage();

  return {
    close: () => browser.close(),
    async act(action, signal) {
      signal.throwIfAborted();
      if (action.action === "switch_tab") {
        const selected = tabs.get(action.tab);
        if (!selected) throw new BrowserNotice("That browser tab has closed.");
        current = selected;
        await selected.bringToFront();
        signal.throwIfAborted();
      }
      const page = current;
      if (!page || page.isClosed()) throw new BrowserNotice("The browser window is closed.");
      if (action.action === "open") {
        await page.goto(action.url, { waitUntil: "domcontentloaded", signal });
      } else if (!webPage(page)) {
        throw new BrowserNotice("Open an HTTP or HTTPS page to use the browser.");
      } else if (action.action === "back") {
        await page.goBack({ waitUntil: "domcontentloaded", signal });
      } else if (action.action === "click") {
        const target = page.getByRef(action.ref);
        await checkLink(target);
        await target.click({ signal });
      } else if (action.action === "fill") {
        const target = page.getByRef(action.ref);
        if (await target.evaluate((element) => element.matches('input[type="password"],input[type="file"],[autocomplete~="one-time-code"],[autocomplete^="cc-"]'))) {
          throw new BrowserNotice("Ask the user to enter this field directly in the browser.");
        }
        await target.fill(action.text, { signal });
      } else if (action.action === "press") {
        const target = page.getByRef(action.ref);
        if (action.key === "Enter" || action.key === "Space") await checkLink(target);
        await target.press(action.key, { signal });
      }
      signal.throwIfAborted();
      const visible = current;
      if (!visible || !webPage(visible)) return "Open an HTTP or HTTPS page to read it.";
      const listing = [...tabs].slice(0, 30).map(([number, tab]) =>
        `Tab ${number}${tab === visible ? " (active)" : ""}: ${tabAddress(tab)}`);
      const snapshot = await visible.ariaSnapshotJSON({ mode: "ai", depth: 24, signal });
      signal.throwIfAborted();
      if (!webPage(visible)) throw new BrowserNotice("The browser page changed. Read it again.");
      return listing.join("\n") + "\n\n" + pageOutline(snapshot);
    },
  };
}

export async function launchHostBrowser(onClose: () => void, signal: AbortSignal): Promise<HostBrowserWindow> {
  const executablePath = await installedBrowser();
  const { chromium } = await import("playwright-core");
  signal.throwIfAborted();
  const env: Record<string, string> = {};
  for (const name of ["PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "DISPLAY", "WAYLAND_DISPLAY",
    "XAUTHORITY", "XDG_RUNTIME_DIR", "XDG_SESSION_TYPE", "DBUS_SESSION_BUS_ADDRESS"]) {
    if (process.env[name] !== undefined) env[name] = process.env[name];
  }
  const browser = await chromium.launch({ executablePath, env, headless: false, chromiumSandbox: true, timeout: 20_000,
    handleSIGINT: false, handleSIGTERM: false, handleSIGHUP: false });
  try {
    signal.throwIfAborted();
    return await createBrowserWindow(browser, onClose);
  } catch (error) {
    await browser.close();
    throw error;
  }
}
