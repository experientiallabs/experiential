import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { spawn } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { composerAction } from "./crew-chat-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
type Banner = { title: string; body: string; closed: boolean };

function environment(root: string, gateway: FakeGateway, extra: Record<string, string> = {}): Record<string, string> {
  return { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_NOTIFICATIONS: "record", ...extra };
}
async function launch(root: string, gateway: FakeGateway, options: { args?: string[]; env?: Record<string, string>; connect?: boolean } = {}): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain", ...options.args ?? []], env: environment(root, gateway, options.env) });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  // The footer's refresh button, in whatever language the window opened in (a saved language survives a restart).
  if (options.connect !== false) await page.locator(".account-signed-out > .icon-button").first().click();
  return { app, page };
}
const banners = (app: ElectronApplication) => app.evaluate(() => ((globalThis as Record<string, unknown>).__crewBanners as Banner[] | undefined ?? []).map(({ title, body, closed }) => ({ title, body, closed })));
async function twoBots(page: Page) {
  return page.evaluate(async () => {
    const ada = await window.desktop.crew.saveBot(null, { name: "Ada", role: "Engineer", personality: "", model: "experiential-large", color: "green" });
    const bo = await window.desktop.crew.saveBot(null, { name: "Bo", role: "Writer", personality: "", model: "experiential-large", color: "blue" });
    return { ada: ada.id, bo: bo.id };
  });
}

test("Crew shell: notifications, the dock badge, a spend cap that pauses a bot, and a link that opens a chat", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-shell-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    ({ app } = await launch(root, gateway, { env: { EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" } }));
    const page = await app.firstWindow();
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    const ids = await twoBots(page);
    await page.reload();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Ada", exact: true }).click();
    const input = page.getByRole("textbox", { name: "Message" });

    // A run in the chat the person is looking at raises no banner.
    // The test runner owns the system's focus, so the window reports focus as the person's would.
    const setFocused = (focused: boolean) => app!.evaluate(({ BrowserWindow }, value) => { const window = BrowserWindow.getAllWindows()[0]!; window.isFocused = () => value; window.emit(value ? "focus" : "blur"); }, focused);
    await setFocused(true);
    gateway.script([{ text: "Hello from Ada.", cost: 0.01 }]);
    await input.fill("Say hello"); await input.press("Enter");
    await expect(page.getByText("Hello from Ada.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    expect(await banners(app)).toEqual([]);

    // A run in another chat raises one banner; a click opens that chat.
    await sidebar.getByRole("button", { name: "Bo", exact: true }).click();
    await setFocused(false);
    gateway.script([{ text: "Ada finished the report.", cost: 0.01, delayMs: 300 }]);
    await page.evaluate((id) => window.desktop.crew.send({ kind: "bot", id }, "Write the report"), ids.ada);
    await expect.poll(() => banners(app!), { timeout: 30_000 }).toEqual([{ title: "Ada", body: "Ada finished the report.", closed: false }]);
    // The dock badge counts unread chats.
    await expect.poll(() => app!.evaluate(({ app: electronApp }) => electronApp.getBadgeCount())).toBe(1);
    await app.evaluate(() => (((globalThis as Record<string, unknown>).__crewBanners) as Array<{ click(): void }>)[0]!.click());
    await expect(page.getByText("Ada finished the report.")).toBeVisible();
    await expect.poll(() => app!.evaluate(({ app: electronApp }) => electronApp.getBadgeCount())).toBe(0);

    // A 5-credit cap: a 6-credit reply crosses it, the bot pauses and the next message waits.
    await page.evaluate((id) => window.desktop.crew.invoke("shell", "setCap", id, { credits: 5, period: "day" }), ids.ada);
    gateway.script([{ text: "That was expensive.", cost: 0.06 }]);
    await input.fill("Do the big job"); await input.press("Enter");
    await expect(page.getByText("That was expensive.")).toBeVisible({ timeout: 30_000 });
    const held = page.getByRole("status", { name: "Waiting messages" });
    await expect(held).toContainText("Ada reached its spend cap");
    const before = gateway.completions().length;
    await input.fill("And one more"); await input.press("Enter");
    await expect(held).toContainText("1 message waits");
    expect(gateway.completions().length).toBe(before);
    await openBotSettings(page, "Usage");
    await expect(page.getByRole("meter", { name: "Spend cap for Ada" })).toHaveAttribute("aria-valuenow", "100");
    await page.screenshot({ path: testInfo.outputPath("crew-cap-light.png") });
    // Raising the cap sends the waiting message.
    gateway.script([{ text: "Sent after the cap.", cost: 0.01 }]);
    await page.evaluate((id) => window.desktop.crew.invoke("shell", "setCap", id, { credits: 50, period: "day" }), ids.ada);
    await expect(page.getByText("Sent after the cap.")).toBeVisible({ timeout: 30_000 });
    await expect(held).toHaveCount(0);

    // A link focuses the window and opens the bot without sending anything.
    const sent = gateway.completions().length;
    await sidebar.getByRole("button", { name: "Ada", exact: true }).click();
    await app.evaluate(({ app: electronApp }, url) => electronApp.emit("open-url", { preventDefault() {} }, url), `exp-crew://bot/${ids.bo}`);
    await expect(page.getByRole("heading", { name: "Say hi to Bo" })).toBeVisible();
    await app.evaluate(({ app: electronApp }) => electronApp.emit("open-url", { preventDefault() {} }, "exp-crew://bot/99999999-9999-4999-8999-999999999999"));
    await expect(page.getByRole("alert")).toContainText("That bot is no longer here.");
    expect(gateway.completions().length).toBe(sent);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew shell: a login launch stays hidden, and so does a second hidden launch", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-hidden-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    ({ app } = await launch(root, gateway, { args: ["--hidden"], env: { EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" }, connect: false }));
    const visible = () => app!.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows().map((window) => window.isVisible()));
    await new Promise((done) => setTimeout(done, 1500));
    expect(await visible()).toEqual([false]);
    // A second launch hands over to the first and exits; with --hidden it leaves the window hidden.
    const executable = createRequire(import.meta.url)("electron") as unknown as string;
    const second = spawn(executable, [resolve("."), "--use-mock-keychain", "--hidden"], { env: environment(root, gateway, { EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" }), stdio: "ignore" });
    const code = await new Promise<number | null>((done) => second.once("exit", done));
    expect(code).toBe(0);
    await new Promise((done) => setTimeout(done, 500));
    expect(await visible()).toEqual([false]);
    // A plain second launch shows it.
    const third = spawn(executable, [resolve("."), "--use-mock-keychain"], { env: environment(root, gateway, { EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" }), stdio: "ignore" });
    await new Promise((done) => third.once("exit", done));
    await expect.poll(visible).toEqual([true]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew shell: first-run setup walks the name, a first bot and permissions, then opens its chat", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-onboarding-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    ({ app } = await launch(root, gateway, { env: { EXP_CODE_DESKTOP_TOUR: "off" } }));
    const page = await app.firstWindow();
    await page.getByRole("dialog", { name: "How do you want to start?" }).getByRole("button", { name: "Start fresh" }).click();
    const dialog = page.getByRole("dialog", { name: "Welcome to Crew" });
    await expect(dialog).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("crew-onboarding-name-light.png") });
    await dialog.getByRole("textbox", { name: "What should your bots call you?" }).fill("Sam");
    await dialog.getByRole("button", { name: "Continue" }).click();
    const bot = page.getByRole("dialog", { name: "Your first bot" });
    await bot.getByRole("textbox", { name: "Name" }).fill("Kit");
    await bot.getByRole("textbox", { name: "Role" }).fill("Helper");
    await page.screenshot({ path: testInfo.outputPath("crew-onboarding-bot-light.png") });
    await bot.getByRole("button", { name: "Create bot" }).click();
    const permissions = page.getByRole("dialog", { name: "Stay in the loop" });
    await expect(permissions.getByRole("switch", { name: "Notifications" })).toBeChecked();
    await page.screenshot({ path: testInfo.outputPath("crew-onboarding-permissions-light.png") });
    await permissions.getByRole("button", { name: "Start chatting" }).click();
    await expect(page.getByRole("heading", { name: "Say hi to Kit" })).toBeVisible();
    await expect(page.getByRole("dialog")).toHaveCount(0);
    // The bots know the person's name.
    gateway.script([{ text: "Hi Sam." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Hello"); await input.press("Enter");
    await expect(page.getByText("Hi Sam.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("The person you work for goes by Sam.");
    // Setup does not come back.
    await app.close(); app = undefined;
    ({ app } = await launch(root, gateway, { env: { EXP_CODE_DESKTOP_TOUR: "off" } }));
    await expect((await app.firstWindow()).getByText("Hi Sam.")).toBeVisible();
    await expect((await app.firstWindow()).getByRole("dialog")).toHaveCount(0);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew shell: choosing another language changes Crew's text and stays after a restart", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-language-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    ({ app } = await launch(root, gateway, { env: { EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" } }));
    const page = await app.firstWindow();
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await page.getByRole("tab", { name: "General", exact: true }).click();
    await page.getByRole("button", { name: /^Language:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: "Deutsch" }).click();
    await expect(page.getByRole("tab", { name: "Mitteilungen", exact: true })).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.getByRole("heading", { name: "Stell deine Crew zusammen" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Diese Crew erstellen" })).toBeVisible();
    expect(await page.evaluate(() => document.documentElement.lang)).toBe("de");
    // Persian turns the window right to left; the choice survives a restart.
    await page.evaluate(() => window.desktop.crew.invoke("shell", "change", { language: "fa" }));
    await expect.poll(() => page.evaluate(() => document.documentElement.dir)).toBe("rtl");
    await app.close(); app = undefined;
    ({ app } = await launch(root, gateway, { env: { EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" } }));
    await expect.poll(() => app!.firstWindow().then((next) => next.evaluate(() => document.documentElement.dir))).toBe("rtl");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew shell: settings search and Advanced mode, a bot's approval level and command allowlist, and a channel cap", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-search-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    ({ app } = await launch(root, gateway, { env: { EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" } }));
    const page = await app.firstWindow();
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    const ids = await twoBots(page);
    const channel = await page.evaluate((bots) => window.desktop.crew.saveChannel(null, { name: "Team", leadId: bots.ada, memberIds: [bots.bo] }), ids);
    await page.reload();
    // The window listens for the menu's Settings event once it has drawn the roster.
    await expect(page.getByRole("button", { name: "Ada", exact: true })).toBeVisible();
    const openSettings = () => app!.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await openSettings();
    const dialog = page.getByRole("dialog", { name: "Settings", exact: true });
    // Search finds a row inside a section and opens it there.
    await dialog.getByRole("searchbox", { name: "Search settings" }).fill("sound");
    await dialog.getByRole("button", { name: /Play a sound/ }).click();
    await expect(dialog.getByRole("heading", { name: "Notifications", level: 3 })).toBeVisible();
    await expect(dialog.locator(".settings-found")).toContainText("Play a sound");
    await dialog.getByRole("searchbox", { name: "Search settings" }).fill("zzz");
    await expect(dialog.getByText('Nothing matches "zzz"')).toBeVisible();
    await dialog.getByRole("button", { name: "Clear search" }).click();
    // Every row title a page shows is something search finds (the sheet indexes what it draws, not a hand-kept list).
    const search = dialog.getByRole("searchbox", { name: "Search settings" });
    const tabs = await dialog.getByRole("tab").allTextContents();
    const titles = new Set<string>();
    for (const tab of tabs) {
      await dialog.getByRole("tab", { name: tab, exact: true }).click();
      await expect(dialog.getByRole("heading", { name: tab, level: 3 }).first()).toBeVisible();
      for (const title of await dialog.getByRole("tabpanel").locator(".settings-row-title").allTextContents()) if (title.trim() && title.length <= 64 && !title.endsWith("...")) titles.add(title.trim()); // A "Checking..." row is a passing state, not a setting.
    }
    expect(titles.size).toBeGreaterThan(40);
    for (const title of ["Theme", "Colors", "Custom theme", "Interface font", "Chat width", "Chat text size", ...titles]) {
      await search.fill(title);
      await expect(dialog.getByRole("list", { name: "Search settings" }).getByRole("button").filter({ hasText: title }).first(), title).toBeVisible();
    }
    await search.fill("");
    await dialog.getByRole("tab", { name: "General", exact: true }).click();
    // Advanced mode (a row of General) off hides Diagnostics; search still finds it, marked.
    await dialog.getByRole("switch", { name: "Advanced mode" }).uncheck();
    await expect(dialog.getByRole("tab", { name: "Diagnostics" })).toHaveCount(0);
    await dialog.getByRole("searchbox", { name: "Search settings" }).fill("diagnostics");
    await expect(dialog.getByRole("button", { name: /Diagnostics/ }).first()).toContainText("Advanced");
    await dialog.getByRole("button", { name: /Diagnostics/ }).first().click();
    await expect(dialog.getByRole("heading", { name: "Diagnostics", level: 3 })).toBeVisible();
    await dialog.getByRole("tab", { name: "General", exact: true }).click();
    await dialog.getByRole("switch", { name: "Advanced mode" }).check();
    await page.keyboard.press("Escape");

    // One approval control per bot: the Usage tab has none of its own.
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Ada", exact: true }).click();
    await openBotSettings(page, "Usage");
    await expect(page.getByRole("combobox", { name: "Approvals for Ada" })).toHaveCount(0);
    // Full access from the chip under the message box, confirmed once: the bot writes a file without the approval strip.
    await page.getByRole("button", { name: /^Before Ada acts:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: /Full access/ }).click();
    await page.getByRole("button", { name: "Turn on Full access" }).click();
    await expect(page.getByRole("button", { name: "Before Ada acts: Full access" })).toBeVisible();
    gateway.script([{ calls: [{ name: "write", arguments: { path: "note.md", content: "hi\n" } }] }, { text: "Wrote it." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Write a note"); await input.press("Enter");
    await expect(page.getByText("Wrote it.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("region", { name: "Tool approval" })).toHaveCount(0);
    // The bot settings panel edits the same value: Ask is back, and an allowed command (even one that chains) runs without asking.
    await openBotSettings(page);
    const settings = page.getByLabel("Ada settings");
    await openBotSettings(page, "Permissions");
    const approval = settings.getByRole("group", { name: "Before Ada acts" });
    await expect(approval.getByRole("radio", { name: /Full access/ })).toBeChecked();
    await approval.getByRole("radio", { name: /Ask for approval/ }).click();
    // The message box's chip always names the level, the default included.
    await expect(page.getByRole("button", { name: "Before Ada acts: Ask for approval" })).toBeVisible();
    await approval.getByRole("textbox", { name: "Commands that run without asking" }).fill("echo allowed && echo twice");
    await approval.getByRole("button", { name: "Add", exact: true }).click();
    await expect(approval.getByRole("listitem")).toContainText("echo allowed && echo twice");
    // One back control, one level up: the page leads to the list, the list's "Ada settings" closes them.
    await settings.locator(".crew-settings-page-back").click();
    await settings.getByRole("button", { name: "Ada settings", exact: true }).click();
    gateway.script([{ calls: [{ name: "bash", arguments: { command: "echo allowed && echo twice" } }] }, { text: "Ran it." }]);
    await input.fill("Run the command"); await input.press("Enter");
    await expect(page.getByText("Ran it.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("region", { name: "Tool approval" })).toHaveCount(0);
    // The chip's menu holds choices only; its last item opens the allowlist the settings panel saved.
    await page.getByRole("button", { name: /^Before Ada acts:/ }).click();
    await expect(page.getByRole("menu", { name: "Before Ada acts" }).getByRole("textbox")).toHaveCount(0);
    await page.getByRole("menuitem", { name: "Edit allowed commands…" }).click();
    await expect(page.getByRole("dialog", { name: "Commands that run without asking" }).getByRole("listitem")).toContainText("echo allowed && echo twice");
    await page.keyboard.press("Escape");

    // A channel uses its answering bot's level: the lead, Ada, until a member answers.
    await sidebar.getByRole("button", { name: "Team", exact: true }).click();
    await expect(page.getByRole("button", { name: "Before Ada acts: Ask for approval" })).toBeVisible();

    // A channel cap counts the channel's runs and keeps its next message.
    await page.evaluate((id) => window.desktop.crew.invoke("shell", "setChannelCap", id, { credits: 2, period: "day" }), channel.id);
    gateway.script([{ text: "Team reply.", cost: 0.03 }]);
    await input.fill("Plan the week"); await input.press("Enter");
    await expect(page.getByText("Team reply.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("status", { name: "Waiting messages" })).toContainText("This channel reached its spend cap", { timeout: 15_000 });
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
