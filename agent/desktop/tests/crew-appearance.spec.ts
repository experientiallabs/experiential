import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));

function environment(root: string, gateway: FakeGateway): Record<string, string> {
  return { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_NOTIFICATIONS: "record", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" };
}
async function launch(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: environment(root, gateway) });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}
/** Clicks the app menu item with this accelerator, as the key press would. */
const menu = (app: ElectronApplication, accelerator: string) => app.evaluate(({ Menu }, wanted) => {
  type Item = { accelerator?: string; click: () => void; submenu?: { items: Item[] } };
  const find = (items: Item[]): Item | undefined => { for (const item of items) { if (item.accelerator === wanted) return item; const inner = item.submenu && find(item.submenu.items); if (inner) return inner; } };
  const item = find(Menu.getApplicationMenu()!.items as unknown as Item[]);
  if (!item) throw new Error(`No menu item for ${wanted}`);
  item.click();
}, accelerator);
const style = (page: Page, selector: string, property: string) => page.evaluate(([css, name]) => getComputedStyle(document.querySelector(css)!).getPropertyValue(name), [selector, property] as const);

test("Crew appearance: themes, chat width and text size, a refused theme, menu shortcuts and find", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-appearance-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway));
    await page.evaluate(async () => {
      await window.desktop.crew.saveBot(null, { name: "Ada", role: "Engineer", personality: "", model: "experiential-large", color: "blue" });
      await window.desktop.crew.saveBot(null, { name: "Bo", role: "Writer", personality: "", model: "experiential-large", color: "green" });
    });
    await page.reload();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Ada", exact: true }).click();
    gateway.script([{ text: "The quick brown fox jumps.", cost: 0.01 }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Tell me a sentence"); await input.press("Enter");
    await expect(page.getByText("The quick brown fox jumps.")).toBeVisible({ timeout: 30_000 });

    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const dialog = page.getByRole("dialog", { name: "Settings", exact: true });
    await dialog.getByRole("tab", { name: "General", exact: true }).click();

    // A theme changes the window's colors.
    const before = await style(page, "body", "background-color");
    await dialog.getByRole("button", { name: /^Colors:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: "Paper" }).click();
    await expect.poll(() => style(page, "body", "background-color")).not.toBe(before);
    await expect.poll(() => page.evaluate(() => document.documentElement.dataset.crewTheme)).toBe("paper");

    // Chat width and text size reach the transcript.
    const transcript = "main .crew-transcript-column";
    await dialog.getByRole("radiogroup", { name: "Chat width" }).getByRole("radio", { name: "Wide" }).check();
    await expect.poll(() => style(page, transcript, "max-width")).toBe("1040px");
    await dialog.getByRole("radiogroup", { name: "Chat text size" }).getByRole("radio", { name: "Large" }).check();
    await expect.poll(() => style(page, ".crew-msg-bot-body", "font-size")).toBe("17px");

    // The bot's color on the person's own messages.
    const bubble = await style(page, ".crew-msg-user .crew-bubble", "background-color");
    await dialog.getByRole("switch", { name: "Use the bot's color for my messages" }).check();
    await expect.poll(() => style(page, ".crew-msg-user .crew-bubble", "background-color")).not.toBe(bubble);

    // A theme file with url() is refused and changes nothing.
    const file = join(root, "bad-theme.json");
    await writeFile(file, JSON.stringify({ name: "Bad", tokens: { "--color-background": "url(https://example.com/x.png)" } }));
    await app.evaluate(({ dialog: electronDialog }, path) => { electronDialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [path] })) as typeof electronDialog.showOpenDialog; }, file);
    await dialog.getByRole("button", { name: "Import theme…" }).click();
    await expect(dialog.getByRole("alert")).toContainText("--color-background must be a hex, rgb(), hsl() or light-dark() color.");
    await expect.poll(() => page.evaluate(() => document.documentElement.dataset.crewTheme)).toBe("paper");
    // A good one applies.
    await writeFile(file, JSON.stringify({ name: "Ink", tokens: { "--color-background": "#102030" } }));
    await dialog.getByRole("button", { name: "Import theme…" }).click();
    await expect.poll(() => style(page, "body", "background-color")).toBe("rgb(16, 32, 48)");
    await page.keyboard.press("Escape");
    await expect(dialog).toHaveCount(0);

    // Settings survive a reload, applied from the cache before the host answers.
    await page.reload();
    await expect.poll(() => page.evaluate(() => document.documentElement.dataset.crewWidth)).toBe("wide");

    // Menu shortcuts: the second chat, then the first; previous chat wraps. The reload above answers
    // from the settings cache first, so wait for the roster before a shortcut can reach a chat.
    await expect(sidebar.getByRole("button", { name: "Bo", exact: true })).toBeVisible();
    await menu(app, "CmdOrCtrl+2");
    await expect(sidebar.getByRole("button", { name: "Bo", exact: true })).toHaveAttribute("aria-current", "page");
    await menu(app, "CmdOrCtrl+1");
    await expect(sidebar.getByRole("button", { name: "Ada", exact: true })).toHaveAttribute("aria-current", "page");
    await menu(app, "CmdOrCtrl+Shift+[");
    await expect(sidebar.getByRole("button", { name: "Bo", exact: true })).toHaveAttribute("aria-current", "page");
    await menu(app, "CmdOrCtrl+1");

    // Find in the conversation.
    await expect(page.getByText("The quick brown fox jumps.")).toBeVisible();
    await menu(app, "CmdOrCtrl+F");
    const find = page.getByRole("search", { name: "Find in this conversation" });
    await find.getByRole("textbox").fill("quick");
    await expect(find.getByRole("status")).toHaveText("1 of 1");
    expect(await page.evaluate(() => CSS.highlights.get("crew-find")?.size)).toBe(1);
    await find.getByRole("textbox").fill("nothing like this");
    await expect(find.getByRole("status")).toHaveText("No results");
    await find.getByRole("textbox").press("Escape");
    await expect(find).toHaveCount(0);

    // New bot opens the bot editor.
    await menu(app, "CmdOrCtrl+N");
    await expect(page.getByRole("dialog")).toBeVisible();
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew appearance: the window reopens where it was left", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-window-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    ({ app } = await launch(root, gateway));
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setBounds({ x: 60, y: 80, width: 1000, height: 700 }));
    const wanted = await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.getBounds());
    await new Promise((done) => setTimeout(done, 700));
    await app.close(); app = undefined;
    ({ app } = await launch(root, gateway));
    expect(await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.getBounds())).toEqual(wanted);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
