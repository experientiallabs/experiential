import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { launchCrew, MODELS, newFromMenu, starterCrew } from "./crew-helpers.js";

/**
 * New bot defaults (Settings, and per department), Random name, a ready-made bot opened in the New
 * bot editor, and Settings for all bots with effort and approval.
 */
test.describe.configure({ timeout: 240_000 });

const STDIO_SERVER = resolve("tests/fixtures/stdio-mcp-server.mjs");
const sidebarOf = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const anyRow = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name: new RegExp(`^${name}(,|$)`) }).first();
const roster = (page: Page) => page.evaluate(() => window.desktop.crew.roster());
const idle = (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 60_000 }).toBe(0);
/** Picks an option of the shared Select: its button reads "Label: value". */
async function choose(scope: Page | ReturnType<Page["getByRole"]>, label: string, option: string | RegExp) {
  await scope.getByRole("button", { name: new RegExp(`^${label}: `) }).click();
  const page = "page" in scope ? scope.page() : scope;
  await page.getByRole("menuitemcheckbox", { name: option }).or(page.getByRole("menuitem", { name: option })).first().click();
}

async function withCrew(body: (context: { app: ElectronApplication; page: Page; gateway: FakeGateway; errors: string[] }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-defaults-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const errors: string[] = [];
    launched.page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(launched.page);
    await body({ app, page: launched.page, gateway, errors });
  } finally {
    await app?.close().catch(() => undefined);
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
}

test("Crew new bot defaults: model, effort and approval reach a new bot, Random name, and a ready-made bot opens in the editor", async () => {
  await withCrew(async ({ app, page, gateway, errors }) => {
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await page.getByRole("tablist", { name: "Settings sections" }).getByRole("tab", { name: "New bot defaults" }).click();
    await choose(page, "Model", /experiential-small/i);
    await choose(page, "Reasoning effort", "High");
    await choose(page, "Approval level", "Auto-accept edits");
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.settings())).botDefaults).toMatchObject({ model: "experiential-small", reasoningEffort: "high", approval: { level: "edits" } });
    await page.keyboard.press("Escape");

    // A new bot takes them: its chip, its first request, and the toast that names its approval level.
    await newFromMenu(page, "New bot");
    let editor = page.getByRole("dialog", { name: "New bot" });
    // Random name never repeats a bot of the crew, however often it is pressed.
    const taken = (await roster(page)).bots.map((bot) => bot.name);
    for (let press = 0; press < 5; press++) {
      await editor.getByRole("button", { name: "Random name" }).click();
      expect(taken).not.toContain(await editor.getByRole("textbox", { name: "Name" }).inputValue());
    }
    await editor.getByRole("textbox", { name: "Name" }).fill("Ivy");
    await editor.getByRole("button", { name: "Create bot" }).click();
    await expect(page.getByRole("status").filter({ hasText: "Made Ivy. Before it acts: Auto-accept edits" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Before Ivy acts: Auto-accept edits" })).toBeVisible();
    gateway.script([{ text: "Hi from Ivy." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("hi");
    await input.press("Enter");
    await expect(page.getByRole("main").getByText("Hi from Ivy.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(gateway.completions().at(-1)).toMatchObject({ model: "experiential-small", reasoning_effort: "high" });

    // Templates > Add opens the editor filled from the ready-made bot; Cancel makes nothing, Create makes it.
    await newFromMenu(page, "Ready-made bots…");
    let gallery = page.getByRole("dialog", { name: "Ready-made bots" });
    await expect(gallery.getByRole("article", { name: "Juniper" })).toContainText("Try: ");
    await gallery.getByRole("button", { name: "Add Forge" }).click();
    editor = page.getByRole("dialog", { name: "New bot" });
    await expect(editor.getByRole("textbox", { name: "Name" })).toHaveValue("Forge");
    await expect(editor.getByRole("textbox", { name: "Role" })).toHaveValue("Coding partner");
    const before = (await roster(page)).bots.length;
    await editor.getByRole("button", { name: "Cancel" }).click();
    await expect.poll(async () => (await roster(page)).bots.length).toBe(before);
    await newFromMenu(page, "Ready-made bots…");
    gallery = page.getByRole("dialog", { name: "Ready-made bots" });
    await gallery.getByRole("button", { name: "Add Forge" }).click();
    await page.getByRole("dialog", { name: "New bot" }).getByRole("button", { name: "Create bot" }).click();
    await expect(anyRow(page, "Forge")).toBeVisible();
    expect(errors).toEqual([]);
  });
});

test("Crew department defaults: approval and an app reach a department's new bot, and Settings for all bots warns before Full access", async () => {
  await withCrew(async ({ page, errors }) => {
    await page.evaluate((command) => window.desktop.addCustomServer({ name: "Fixture", transport: "stdio", command: "node", args: [command] }, { enabled: true }), STDIO_SERVER);
    await newFromMenu(page, "New department");
    let dialog = page.getByRole("dialog", { name: "Create department" });
    await dialog.getByRole("textbox", { name: "Department name" }).fill("Research");
    await dialog.getByRole("checkbox", { name: "Orin" }).check();
    await dialog.getByRole("checkbox", { name: "Wren" }).check();
    await dialog.getByRole("button", { name: "Create department" }).click();
    const departments = sidebarOf(page).getByRole("group", { name: "Departments" });
    await departments.getByRole("button", { name: "Actions for Research" }).click();
    await page.getByRole("menuitem", { name: "New bot defaults" }).click();
    dialog = page.getByRole("dialog", { name: /Research/ });
    await choose(dialog, "Approval level", "Auto-accept edits");
    await dialog.getByRole("group", { name: "Apps" }).getByRole("checkbox").first().check();
    await dialog.getByRole("button", { name: /^Save/ }).click();

    // A new bot of the department: the editor says the defaults apply, and the bot carries both.
    await departments.getByRole("button", { name: "Actions for Research" }).click();
    await page.getByRole("menuitem", { name: "New bot", exact: true }).click();
    const editor = page.getByRole("dialog", { name: "New bot" });
    await expect(editor.getByRole("note")).toHaveText("Defaults from Research applied");
    await editor.getByRole("textbox", { name: "Name" }).fill("Kit");
    await editor.getByRole("button", { name: "Create bot" }).click();
    await expect.poll(async () => {
      const kit = (await roster(page)).bots.find((bot) => bot.name === "Kit");
      if (!kit) return null;
      const conversation = (await page.evaluate(() => window.desktop.state())).conversations.find((entry) => entry.id === kit.conversationId);
      return { level: kit.settings.approval.level, apps: conversation?.connectors?.length ?? 0 };
    }, { timeout: 15_000 }).toEqual({ level: "edits", apps: 1 });

    // Settings for all bots: Full access says what it means before Apply, then every bot changes.
    await departments.getByRole("button", { name: "Actions for Research" }).click();
    await page.getByRole("menuitem", { name: "Settings for all bots…" }).click();
    dialog = page.getByRole("dialog", { name: /Research/ });
    await choose(dialog, "Approval level", "Full access");
    await expect(dialog.getByRole("note")).toContainText("will act without asking");
    await dialog.getByRole("button", { name: /^Apply/ }).click();
    await expect(dialog.getByRole("status")).toContainText("3 applied");
    expect((await roster(page)).bots.filter((bot) => ["Orin", "Wren", "Kit"].includes(bot.name)).every((bot) => bot.settings.approval.level === "full")).toBe(true);
    expect(errors).toEqual([]);
  });
});

test("Crew new bot defaults: a new profile (discovery on) reaches the section in Settings and the sidebar's folding headings", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-defaults-fresh-"));
  const gateway = await startFakeGateway([], MODELS);
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
    PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_DISCOVERY: "on" } });
  try {
    await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    const page = await app.firstWindow();
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await page.evaluate(async () => { await window.desktop.crew.saveBot(null, { name: "Ada", role: "Planner", personality: "", model: "experiential-large", color: "green" }); });
    await page.reload();
    await expect(anyRow(page, "Ada")).toBeVisible();
    // The Bots heading folds its section from the first bot on.
    await sidebarOf(page).getByRole("button", { name: /^Bots/ }).click();
    await expect(anyRow(page, "Ada")).toHaveCount(0);
    await sidebarOf(page).getByRole("button", { name: /^Bots/ }).click();
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await page.getByRole("tablist", { name: "Settings sections" }).getByRole("tab", { name: "New bot defaults" }).click();
    await expect(page.getByRole("button", { name: /^Approval level: / })).toBeVisible();
  } finally {
    await app.close().catch(() => undefined);
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
