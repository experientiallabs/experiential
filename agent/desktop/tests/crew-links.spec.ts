import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const OFF = { EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" };
const SHOTS = process.env.CREW_SHOTS_DIR;

function environment(root: string, gateway: FakeGateway, extra: Record<string, string>): Record<string, string> {
  return { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_NOTIFICATIONS: "record", ...extra };
}
async function launch(root: string, gateway: FakeGateway, extra: Record<string, string> = OFF): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: environment(root, gateway, extra) });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}
/** The system handing Crew a link, as macOS does with `open-url`. */
const openLink = (app: ElectronApplication, url: string) => app.evaluate(({ app: electronApp }, link) => electronApp.emit("open-url", { preventDefault() {} }, link), url);
const put = async (path: string, text: string) => { await mkdir(dirname(path), { recursive: true }); await writeFile(path, text); };
const titles = (app: ElectronApplication) => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().map((window) => window.getTitle()));
async function shots(app: ElectronApplication, page: Page, name: string) {
  if (!SHOTS) return;
  for (const width of [1220, 780]) {
    await app.evaluate(({ BrowserWindow }, w) => BrowserWindow.getAllWindows()[0]!.setSize(w, 840), width);
    await page.waitForTimeout(250);
    const suffix = width === 780 ? "-780" : "";
    await page.screenshot({ path: join(SHOTS, `${name}-light${suffix}.png`) });
    await page.emulateMedia({ colorScheme: "dark" }); await page.waitForTimeout(150);
    await page.screenshot({ path: join(SHOTS, `${name}-dark${suffix}.png`) });
    await page.emulateMedia({ colorScheme: "light" });
  }
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1220, 840));
}

const APP_ID = "0123456789abcdef";
const APP_PAGE = "<!doctype html><html><head><title>Board</title></head><body><h1>Budget board</h1></body></html>";

test("Crew links: an install link opens the review and adds nothing until confirmed; an app link opens a saved app", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-links-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    // A saved app, as the apps feature keeps it.
    const now = Date.now();
    await put(join(root, "app", "crew", "localapps", "apps.json"), JSON.stringify({ version: 1, apps: [{ id: APP_ID, name: "Budget board", chat: { kind: "bot", id: "99999999-9999-4999-8999-999999999999" },
      conversationId: "99999999-9999-4999-8999-999999999998", chatName: "Nova", source: "board.html", createdAt: now, updatedAt: now,
      versions: [{ n: 1, createdAt: now, hash: "0".repeat(64), files: ["board.html"], bytes: APP_PAGE.length }], kept: null }] }));
    await put(join(root, "app", "crew", "localapps", "apps", APP_ID, "v1", "board.html"), APP_PAGE);
    let page: Page;
    ({ app, page } = await launch(root, gateway));
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    const bots = () => page.evaluate(async () => (await window.desktop.crew.roster()).bots.length);
    expect(await bots()).toBe(0);

    // A template link opens its review; the roster is unchanged until Add.
    await openLink(app, "exp-crew://install?template=launch-team");
    const review = page.getByRole("dialog", { name: "Review Launch team" });
    await expect(review).toBeVisible();
    await expect(review.getByRole("region", { name: "Bots" })).toBeVisible();
    await shots(app, page, "install-review");
    expect(await bots()).toBe(0);
    await review.getByRole("button", { name: "Cancel" }).click();
    await expect(review).toHaveCount(0);
    expect(await bots()).toBe(0);
    await openLink(app, "exp-crew://install?template=launch-team");
    await page.getByRole("dialog", { name: "Review Launch team" }).getByRole("button", { name: "Add to crew" }).click();
    await expect(page.getByRole("dialog", { name: "Added to your crew" })).toBeVisible();
    expect(await bots()).toBeGreaterThan(0);
    await page.getByRole("dialog", { name: "Added to your crew" }).getByRole("button", { name: "Done" }).click();

    // Unsafe addresses are refused before anything is fetched; an address that cannot be read says why.
    await openLink(app, `exp-crew://install?url=${encodeURIComponent("http://example.com/team.crew.md")}`);
    await expect(page.getByRole("alert")).toContainText("Only https links to a public address can install a Crew file.");
    await shots(app, page, "install-refused");
    await openLink(app, `exp-crew://install?url=${encodeURIComponent("https://127.0.0.1/team.crew.md")}`);
    await expect(page.getByRole("alert")).toContainText("This install link cannot be opened.");
    await openLink(app, `exp-crew://install?url=${encodeURIComponent("https://crew-links-test.invalid/team.crew.md")}`);
    await expect(page.getByRole("alert")).toContainText("Could not open the Crew file from this link.");
    await expect(page.getByRole("dialog")).toHaveCount(0);

    // An app link opens the saved app in its own window; an unknown one says so.
    await openLink(app, `exp-crew://app/${APP_ID}`);
    await expect.poll(() => titles(app!)).toContain("Budget board");
    const appWindow = await app.waitForEvent("window", { predicate: (window) => window.url().includes(`app-${APP_ID}-v1`) }).catch(() => null)
      ?? app.windows().find((window) => window.url().includes(`app-${APP_ID}-v1`))!;
    await expect(appWindow.getByRole("heading", { name: "Budget board" })).toBeVisible();
    await openLink(app, "exp-crew://app/fedcba9876543210");
    await expect(page.getByRole("alert")).toContainText("That app is no longer here.");
    expect(gateway.completions()).toHaveLength(0);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew setup: offers skills and MCP servers from other AI apps, shows them, and adds only what is chosen", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-setup-import-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    await put(join(root, ".claude", "skills", "essay", "SKILL.md"), "---\nname: essay\ndescription: Write a short essay.\n---\n\nWrite it.\n");
    await put(join(root, ".claude", "skills", "haiku", "SKILL.md"), "---\nname: haiku\ndescription: Write a haiku.\n---\n\nThree lines.\n");
    await put(join(root, ".cursor", "mcp.json"), JSON.stringify({ mcpServers: { tracker: { url: "https://tracker.example.com/mcp" } } }));
    let page: Page;
    ({ app, page } = await launch(root, gateway, { EXP_CODE_DESKTOP_TOUR: "off" }));
    await page.getByRole("dialog", { name: "Welcome to Crew" }).getByRole("button", { name: "Continue" }).click();
    const bot = page.getByRole("dialog", { name: "Your first bot" });
    await bot.getByRole("textbox", { name: "Name" }).fill("Kit");
    await bot.getByRole("button", { name: "Create bot" }).click();
    const step = page.getByRole("dialog", { name: "Bring in from your AI apps" });
    await expect(step).toBeVisible();
    await expect(step.getByText("3 of 4", { exact: true })).toBeVisible();
    // What would come in is listed, each one chosen by a checkbox; nothing is added yet.
    await expect(step.getByRole("switch", { name: "Bring in essay" })).toBeChecked();
    await expect(step.getByRole("switch", { name: "Bring in tracker" })).toBeChecked();
    await shots(app, page, "setup-import");
    const appSkills = () => page.evaluate(async () => (await window.desktop.crew.invoke("plugins", "aiApps") as Array<{ skills: Array<{ name: string; state: string }> }>)
      .flatMap((group) => group.skills).filter((skill) => skill.state === "present").map((skill) => skill.name));
    expect(await appSkills()).toEqual([]);
    await step.getByRole("switch", { name: "Bring in haiku" }).uncheck();
    await step.getByRole("switch", { name: "Bring in tracker" }).uncheck();
    await step.getByRole("button", { name: "Bring them in" }).click();
    await expect(step.getByRole("status")).toContainText("Brought in 1 skill.");
    await step.getByRole("button", { name: "Continue" }).click();
    const permissions = page.getByRole("dialog", { name: "Stay in the loop" });
    await expect(permissions.getByText("4 of 4", { exact: true })).toBeVisible();
    await permissions.getByRole("button", { name: "Start chatting" }).click();
    await expect(page.getByRole("dialog")).toHaveCount(0);
    expect(await appSkills()).toEqual(["essay"]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew setup: Skip leaves the other AI apps' skills where they are", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-setup-skip-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    await put(join(root, ".claude", "skills", "essay", "SKILL.md"), "---\nname: essay\ndescription: Write a short essay.\n---\n\nWrite it.\n");
    let page: Page;
    ({ app, page } = await launch(root, gateway, { EXP_CODE_DESKTOP_TOUR: "off" }));
    await page.getByRole("dialog", { name: "Welcome to Crew" }).getByRole("button", { name: "Continue" }).click();
    const bot = page.getByRole("dialog", { name: "Your first bot" });
    await bot.getByRole("textbox", { name: "Name" }).fill("Kit");
    await bot.getByRole("button", { name: "Create bot" }).click();
    const step = page.getByRole("dialog", { name: "Bring in from your AI apps" });
    await step.getByRole("button", { name: "Skip", exact: true }).click();
    await page.getByRole("dialog", { name: "Stay in the loop" }).getByRole("button", { name: "Start chatting" }).click();
    const states = await page.evaluate(async () => (await window.desktop.crew.invoke("plugins", "aiApps") as Array<{ skills: Array<{ state: string }> }>).flatMap((group) => group.skills).map((skill) => skill.state));
    expect(states).toEqual(["new"]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew appearance: a compact window frame is saved, asks to restart, and the next start has the thin top bar", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-frame-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway));
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const dialog = page.getByRole("dialog", { name: "Settings" });
    await dialog.getByRole("tab", { name: "Appearance", exact: true }).click();
    const frame = dialog.getByRole("radiogroup", { name: "Window frame" });
    await expect(frame.getByRole("radio", { name: "Standard" })).toBeChecked();
    await frame.getByRole("radio", { name: "Compact" }).check();
    await expect(page.locator("html")).toHaveAttribute("data-crew-frame", "compact");
    const mac = process.platform === "darwin";
    const restart = dialog.getByRole("button", { name: "Restart now" });
    if (mac) {
      await expect(restart).toBeVisible();
      await shots(app, page, "frame-restart");
      // Restart starts the app again; the test only records that it asked.
      await app.evaluate(({ app: electronApp }) => {
        const marks = (globalThis as Record<string, unknown>).__restart = [] as string[];
        (globalThis as Record<string, unknown>).__restore = { relaunch: electronApp.relaunch, quit: electronApp.quit };
        electronApp.relaunch = () => { marks.push("relaunch"); };
        electronApp.quit = () => { marks.push("quit"); };
      });
      await restart.click();
      await expect.poll(() => app!.evaluate(() => (globalThis as Record<string, unknown>).__restart)).toEqual(["relaunch", "quit"]);
    } else {
      await expect(restart).toHaveCount(0);
    }
    expect(JSON.parse(await readFile(join(root, "app", "crew", "appearance", "prefs.json"), "utf8")).windowFrame).toBe("compact");
    await app.evaluate(({ app: electronApp }) => {
      const saved = (globalThis as Record<string, unknown>).__restore as { relaunch: typeof electronApp.relaunch; quit: typeof electronApp.quit } | undefined;
      if (saved) { electronApp.relaunch = saved.relaunch; electronApp.quit = saved.quit; }
    });
    await app.close(); app = undefined;

    ({ app, page } = await launch(root, gateway));
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    await expect(page.locator("html")).toHaveAttribute("data-crew-frame", "compact");
    if (mac) await expect(page.locator("html")).toHaveAttribute("data-crew-top-bar", "");
    await shots(app, page, "frame-compact");
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await page.getByRole("dialog", { name: "Settings" }).getByRole("tab", { name: "Appearance", exact: true }).click();
    await expect(page.getByRole("button", { name: "Restart now" })).toHaveCount(0);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
