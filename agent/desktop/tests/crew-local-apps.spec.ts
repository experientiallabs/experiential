import { _electron as electron, expect, test, type ElectronApplication, type Frame, type Page } from "@playwright/test";
import { mkdir, mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { openWorkView } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const SHOTS = join(homedir(), ".explabs-ops/desktop-ui/parity/built/p8");

async function launchCrew(root: string, gateway: FakeGateway, ready: (page: Page) => Promise<void>): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await ready(page);
  return { app, page };
}

/** Light and dark, at the default width and at the 780px minimum. */
async function shots(app: ElectronApplication, page: Page, name: string) {
  if (process.env.CREW_SHOTS !== "1") return;
  await mkdir(SHOTS, { recursive: true });
  for (const width of [1220, 780]) {
    await app.evaluate(({ BrowserWindow }, w) => BrowserWindow.getAllWindows().find((window) => window.getTitle() === "Exp Desktop Crew")!.setSize(w, 840), width);
    await page.waitForTimeout(300);
    const suffix = width === 780 ? "-780" : "";
    await page.screenshot({ path: join(SHOTS, `H-${name}-light${suffix}.png`) });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.waitForTimeout(150);
    await page.screenshot({ path: join(SHOTS, `H-${name}-dark${suffix}.png`) });
    await page.emulateMedia({ colorScheme: "light" });
  }
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().find((window) => window.getTitle() === "Exp Desktop Crew")!.setSize(1220, 840));
}

const pageV1 = `<!doctype html><html><head><title>Budget board</title><link rel="stylesheet" href="style.css"></head>
<body><h1 id="title">Budget v1</h1><p id="probe"></p><a id="away" href="https://example.com/">away</a>
<script>document.getElementById("probe").textContent = [typeof require, typeof window.desktop, typeof process].join(",");</script></body></html>`;
const pageV2 = pageV1.replace("Budget v1", "Budget v2");

/** Sandbox probes from inside a page: nothing of the app or Node, and no way out. */
async function probe(target: Page | Frame) {
  return target.evaluate(async () => {
    let fetched = "blocked";
    try { await fetch("https://example.com/"); fetched = "reached"; } catch { /* no network */ }
    let opened = "blocked";
    try { opened = window.open("https://example.com/") ? "opened" : "blocked"; } catch { /* denied */ }
    let parent = "blocked";
    try { parent = typeof (window.top as unknown as { desktop?: unknown }).desktop; } catch { /* cross-origin */ }
    return { require: typeof (globalThis as { require?: unknown }).require, desktop: typeof (window as { desktop?: unknown }).desktop,
      process: typeof (globalThis as { process?: unknown }).process, fetched, opened, parent };
  });
}

test("Crew local apps: save a page a bot wrote, open it sandboxed in its own window, and get a version when the bot rewrites it", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-apps-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();

    // Nova writes a page and its style sheet, then shows it in the chat.
    gateway.script([
      { calls: [{ name: "write", arguments: { path: "board/index.html", content: pageV1 } }] },
      { calls: [{ name: "write", arguments: { path: "board/style.css", content: "h1 { color: rgb(22, 138, 73) }" } }] },
      { calls: [{ name: "crew_show_page", arguments: { path: "board/index.html" } }] },
      { text: "Here is your budget board." },
    ]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Build me a budget board page");
    await input.press("Enter");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("Here is your budget board.")).toBeVisible({ timeout: 30_000 });
    // The shown page runs in the transcript, in a sandbox of its own.
    const inline = page.getByRole("region", { name: "Page board/index.html" });
    await expect(inline).toBeVisible();
    const shownFrame = page.frameLocator('iframe[title="board/index.html"]');
    await expect(shownFrame.locator("#title")).toHaveText("Budget v1");
    await expect(shownFrame.locator("#probe")).toHaveText("undefined,undefined,undefined");
    await expect(shownFrame.locator("h1")).toHaveCSS("color", "rgb(22, 138, 73)");
    await shots(app, page, "inline-page");

    // The Pages work view lists the page: preview it beside the chat.
    await openWorkView(page, "Pages");
    const pages = page.getByRole("region", { name: "Pages" });
    await pages.getByRole("button", { name: "board/index.html", exact: true }).click();
    const preview = page.getByRole("complementary", { name: "Preview of index.html" });
    await expect(preview).toBeVisible();
    await expect(page.frameLocator('iframe[title="Preview of index.html"]').locator("#title")).toHaveText("Budget v1");
    await shots(app, page, "preview");
    await preview.getByRole("button", { name: "Close preview" }).click();

    // Save as app opens the app view.
    await pages.getByRole("button", { name: "Save board/index.html as app" }).click();
    const viewer = page.getByRole("dialog", { name: "Budget board" });
    await expect(viewer).toBeVisible();
    await expect(viewer).toContainText("By Nova");
    const appFrame = page.frames().find((frame) => frame.url().startsWith("crew-app://app-"));
    await expect.poll(() => page.frames().some((frame) => frame.url().startsWith("crew-app://app-"))).toBe(true);
    const framed = await probe(appFrame ?? page.frames().find((frame) => frame.url().startsWith("crew-app://app-"))!);
    expect(framed).toMatchObject({ require: "undefined", desktop: "undefined", process: "undefined", fetched: "blocked", opened: "blocked", parent: "blocked" });
    await shots(app, page, "app-view");

    // Its own window: no preload, no Node, no network, no navigation away, no new windows.
    const opened = app.waitForEvent("window");
    await viewer.getByRole("button", { name: "Own window" }).click();
    const own = await opened;
    await expect(own.locator("#title")).toHaveText("Budget v1");
    expect(await probe(own)).toMatchObject({ require: "undefined", desktop: "undefined", process: "undefined", fetched: "blocked", opened: "blocked" });
    // Navigations are refused by the window, so they never finish; read the address from the page itself.
    const before = await own.evaluate(() => location.href);
    await own.evaluate(() => { document.getElementById("away")!.click(); setTimeout(() => { location.href = "https://example.com/"; }, 0); });
    await new Promise((done) => setTimeout(done, 800));
    expect(await own.evaluate(() => location.href)).toBe(before);
    const ownTitle = () => own.evaluate(() => document.getElementById("title")?.textContent).catch(() => null);
    expect(await ownTitle()).toBe("Budget v1");
    expect(await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().map((window) => window.getTitle()).sort())).toEqual(["Budget board", "Exp Desktop Crew"]);

    // The bot rewrites the page: the app gets a version, and the open window shows it.
    await viewer.getByRole("button", { name: "Close" }).click();
    gateway.script([
      { calls: [{ name: "write", arguments: { path: "board/index.html", content: pageV2 } }] },
      { text: "Updated the board." },
    ]);
    await input.fill("Make it v2");
    await input.press("Enter");
    await expect(page.getByText("Updated the board.")).toBeVisible({ timeout: 30_000 });
    await expect.poll(ownTitle, { timeout: 15_000 }).toBe("Budget v2");

    // The Apps page lists it; its versions menu shows both, and keeping version 1 shows it again.
    await openWorkspaceEntry(page, "Apps");
    const appsPage = page.getByRole("region", { name: "Apps", exact: true });
    const saved = appsPage.getByRole("region", { name: "Saved apps" });
    await expect(saved.getByRole("button", { name: "Open Budget board" })).toBeVisible();
    await shots(app, page, "saved-apps");
    await saved.getByRole("button", { name: "Open Budget board" }).click();
    await viewer.getByRole("button", { name: "Newest" }).click();
    const versions = viewer.getByRole("menu", { name: "Versions" });
    await expect(versions.getByRole("menuitemcheckbox")).toHaveCount(3);
    await shots(app, page, "versions");
    await versions.getByRole("menuitemcheckbox", { name: /Version 1/ }).click();
    await expect(viewer.getByRole("button", { name: "Version 1" })).toBeVisible();
    await expect(page.frameLocator('dialog iframe[title="Budget board"]').locator("#title")).toHaveText("Budget v1");
    await expect.poll(ownTitle, { timeout: 15_000 }).toBe("Budget v1");

    // Rename and remove (with Undo) from the card's menu.
    await viewer.getByRole("button", { name: "Close" }).click();
    await saved.getByRole("button", { name: "More for Budget board" }).click();
    await page.getByRole("menuitem", { name: "Rename" }).click();
    const rename = saved.getByRole("textbox", { name: "Rename Budget board" });
    await rename.fill("Family budget");
    await rename.press("Enter");
    await expect(saved.getByRole("button", { name: "Open Family budget" })).toBeVisible();
    await saved.getByRole("button", { name: "More for Family budget" }).click();
    await page.getByRole("menuitem", { name: "Remove" }).click();
    // The page's only app is gone, so it reads as one empty state; the toast's Undo brings the app back.
    await expect(appsPage).toContainText("No apps yet");
    await page.getByRole("button", { name: "Undo" }).click();
    await expect(saved.getByRole("button", { name: "Open Family budget" })).toBeVisible();
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew local apps: an app's window reopens at the size it was left, and Add to desktop writes a launcher that Remove deletes", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-apps-desk-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    await page.getByRole("button", { name: "Create this crew" }).click();
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script([{ calls: [{ name: "write", arguments: { path: "board/index.html", content: pageV1 } }] }, { text: "Wrote it." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Write the board");
    await input.press("Enter");
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Wrote it.")).toBeVisible({ timeout: 30_000 });
    // Setup: save the page as an app.
    await page.evaluate(async () => {
      const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
      await window.desktop.crew.invoke("localapps", "save", { kind: "bot", id: nova.id }, "board/index.html");
    });
    const desktop = join(root, "Desktop");
    await mkdir(desktop, { recursive: true });
    await app.evaluate(({ app: electronApp }, folder) => electronApp.setPath("desktop", folder), desktop);
    await openWorkspaceEntry(page, "Apps");
    const saved = page.getByRole("region", { name: "Apps", exact: true }).getByRole("region", { name: "Saved apps" });
    const menu = async (item: string) => { await saved.getByRole("button", { name: "More for Budget board" }).click(); await page.getByRole("menuitem", { name: item }).click(); };

    // Its own window, resized and closed, opens again at that size.
    const own = (title: string) => app!.evaluate(({ BrowserWindow }, name) => { const window = BrowserWindow.getAllWindows().find((entry) => entry.getTitle() === name); return window ? window.getSize() : null; }, title);
    await menu("Open in its own window");
    await expect.poll(() => own("Budget board")).toEqual([1040, 760]);
    await app.evaluate(({ BrowserWindow }) => { const window = BrowserWindow.getAllWindows().find((entry) => entry.getTitle() === "Budget board")!; window.setSize(900, 600); window.close(); });
    await expect.poll(() => own("Budget board")).toBeNull();
    await menu("Open in its own window");
    await expect.poll(() => own("Budget board")).toEqual([900, 600]);

    // Add to desktop: one launcher whose target is the app's link; Remove deletes it.
    await menu("Add to desktop");
    await expect.poll(() => readdir(desktop)).toHaveLength(1);
    const [file] = await readdir(desktop);
    const id = await page.evaluate(async () => ((await window.desktop.crew.invoke("localapps", "list")) as { id: string }[])[0]!.id);
    expect(await readFile(join(desktop, file!), "utf8")).toContain(`exp-crew://app/${id}`);
    await menu("Remove from desktop");
    await expect.poll(() => readdir(desktop)).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
