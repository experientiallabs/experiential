import { readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import type { ExtensionInfo } from "./api.js";

/** Chrome's extension ids: 32 letters a to p. */
export const EXTENSION_ID = /^[a-p]{32}$/;
/** A page path inside an extension: plain relative segments only. */
const PAGE_PATH = /^(?!.*\.\.)[A-Za-z0-9_./-]{1,200}$/;
export const isExtensionPage = (path: unknown): path is string => typeof path === "string" && PAGE_PATH.test(path) && !path.startsWith("/");

interface Manifest {
  name?: string; version?: string; default_locale?: string;
  options_page?: string; options_ui?: { page?: string };
  action?: { default_popup?: string }; browser_action?: { default_popup?: string }; page_action?: { default_popup?: string };
}

/** A `__MSG_name__` manifest string, read from the extension's default locale. */
async function localized(folder: string, value: string | undefined, locale: string | undefined): Promise<string | undefined> {
  const key = value && /^__MSG_(\w+)__$/.exec(value)?.[1];
  if (!key) return value;
  try {
    const messages = JSON.parse(await readFile(join(folder, "_locales", (locale ?? "en").replace(/[^A-Za-z_-]/g, ""), "messages.json"), "utf8")) as Record<string, { message?: string }>;
    const entry = Object.entries(messages).find(([name]) => name.toLowerCase() === key.toLowerCase());
    return entry?.[1].message ?? value;
  } catch { return value; }
}

/** The extension folders a Chrome profile keeps: `<profile>/Default/Extensions/<id>/<version>/manifest.json`. */
export async function installedExtensions(profileFolder: string): Promise<ExtensionInfo[]> {
  const root = join(profileFolder, "Default", "Extensions");
  const ids = (await readdir(root).catch(() => [] as string[])).filter((name) => EXTENSION_ID.test(name)).sort();
  const list: ExtensionInfo[] = [];
  for (const id of ids) {
    const versions = (await readdir(join(root, id)).catch(() => [] as string[])).filter((name) => /^[\w.]{1,40}$/.test(name)).sort();
    const version = versions.at(-1);
    if (!version) continue;
    const folder = join(root, id, version);
    let manifest: Manifest;
    try { manifest = JSON.parse(await readFile(join(folder, "manifest.json"), "utf8")) as Manifest; } catch { continue; }
    const pages: ExtensionInfo["pages"] = [];
    const popup = manifest.action?.default_popup ?? manifest.browser_action?.default_popup ?? manifest.page_action?.default_popup;
    const options = manifest.options_ui?.page ?? manifest.options_page;
    if (isExtensionPage(popup)) pages.push({ kind: "popup", path: popup });
    if (isExtensionPage(options) && options !== popup) pages.push({ kind: "options", path: options });
    const name = (await localized(folder, manifest.name, manifest.default_locale))?.slice(0, 80) || id;
    list.push({ id, name, version: (manifest.version ?? version).slice(0, 40), running: false, pages });
  }
  return list;
}

/**
 * The extensions of a bot's browser: those its profile holds, marked running when one of the live
 * `chrome-extension://` addresses (background pages, workers, open tabs) belongs to them; a running
 * extension the profile folder does not hold (loaded from elsewhere) is listed with the page it shows.
 */
export function mergeRunning(installed: ExtensionInfo[], live: readonly string[]): ExtensionInfo[] {
  const list = installed.map((entry) => ({ ...entry, pages: [...entry.pages] }));
  for (const address of live) {
    const url = URL.parse(address);
    if (!url || url.protocol !== "chrome-extension:" || !EXTENSION_ID.test(url.hostname)) continue;
    const path = url.pathname.replace(/^\//, "");
    let entry = list.find((item) => item.id === url.hostname);
    if (!entry) { entry = { id: url.hostname, name: url.hostname, version: "", running: true, pages: [] }; list.push(entry); }
    entry.running = true;
    // A page that is open now can be opened again; a background script cannot be shown.
    if (path.endsWith(".html") && isExtensionPage(path) && !entry.pages.some((page) => page.path === path) && !/background/i.test(path)) entry.pages.push({ kind: "page", path });
  }
  return list;
}

export const extensionPageUrl = (id: string, path: string): string => `chrome-extension://${id}/${path}`;
