import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { extensionPageUrl, installedExtensions, isExtensionPage, mergeRunning } from "./extensions.js";

const ID = "b".repeat(32);

it("lists the extensions a profile holds, with localized names and their popup and options pages", async () => {
  const root = await mkdtemp(join(tmpdir(), "bb-ext-"));
  try {
    expect(await installedExtensions(root)).toEqual([]);
    const folder = join(root, "Default", "Extensions", ID, "2.1_0");
    await mkdir(join(folder, "_locales", "en"), { recursive: true });
    await writeFile(join(folder, "manifest.json"), JSON.stringify({ name: "__MSG_appName__", version: "2.1", default_locale: "en", browser_action: { default_popup: "popup.html" }, options_ui: { page: "../escape.html" } }));
    await writeFile(join(folder, "_locales", "en", "messages.json"), JSON.stringify({ appName: { message: "Reader" } }));
    await mkdir(join(root, "Default", "Extensions", "not-an-id"), { recursive: true });
    expect(await installedExtensions(root)).toEqual([{ id: ID, name: "Reader", version: "2.1", running: false, pages: [{ kind: "popup", path: "popup.html" }] }]);
  } finally { await rm(root, { recursive: true, force: true }); }
});

it("marks running extensions and adds pages open now, never a background page", () => {
  const other = "c".repeat(32);
  const list = mergeRunning([{ id: ID, name: "Reader", version: "1", running: false, pages: [] }], [`chrome-extension://${ID}/background.html`, `chrome-extension://${other}/panel/view.html`, "https://example.com/", `chrome-extension://${other}/sw.js`]);
  expect(list).toEqual([
    { id: ID, name: "Reader", version: "1", running: true, pages: [] },
    { id: other, name: other, version: "", running: true, pages: [{ kind: "page", path: "panel/view.html" }] },
  ]);
  expect(isExtensionPage("a/../b.html")).toBe(false);
  expect(isExtensionPage("/abs.html")).toBe(false);
  expect(extensionPageUrl(ID, "popup.html")).toBe(`chrome-extension://${ID}/popup.html`);
});
