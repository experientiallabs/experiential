import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { execFileSync, spawn } from "node:child_process";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { idle, say, withCrew } from "./crew-chat-helpers.js";
import { MODELS, newFromMenu, rosterPath, starterCrew } from "./crew-helpers.js";

const PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=";
const env = (root: string, gatewayUrl: string) => ({
  PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
  ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
  EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gatewayUrl,
  EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off",
});
async function launch(root: string, gatewayUrl: string, discovery = false): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: { ...env(root, gatewayUrl), ...discovery ? { EXP_CODE_DESKTOP_DISCOVERY: "on" } : {} } });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gatewayUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}
const openSettings = (app: ElectronApplication) => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
const settings = (page: Page) => page.getByRole("dialog", { name: "Settings", exact: true });

test("Crew runner: a bot's process that dies mid-turn ends the turn with a status line, and Retry answers", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway) => {
    gateway.script([{ text: "Never arrives.", delayMs: 60_000 }]);
    await say(page, "Take your time");
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible({ timeout: 15_000 });
    // The runner is a child process with the run's session folder in its arguments: end it like a crash.
    const pids = () => execFileSync("ps", ["-axo", "pid=,command="], { encoding: "utf8" }).split("\n")
      .filter((line) => line.includes("desktop-runner.mjs") && line.includes("exp-desktop-crew-chat-")).map((line) => Number(line.trim().split(/\s+/)[0]));
    await expect.poll(() => pids().length, { timeout: 15_000 }).toBeGreaterThan(0);
    for (const pid of pids()) process.kill(pid, "SIGKILL");
    await expect(page.getByText("Nova's process stopped unexpectedly. Try again.")).toBeVisible({ timeout: 20_000 });
    // Not the restart wording.
    await expect(page.getByText("This turn was interrupted when the app restarted.", { exact: false })).toHaveCount(0);
    // Background calls (a title) may share the script: every later answer is the same.
    gateway.script(Array.from({ length: 4 }, () => ({ text: "Back again." })));
    await page.getByRole("button", { name: "Retry", exact: true }).last().click();
    await expect(page.getByText("Back again.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
  });
});

test("Crew startup: a start that fails writes logs/startup.log with the reason and exits", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-startup-"));
  try {
    const electronPath = createRequire(import.meta.url)("electron") as unknown as string;
    // --no-sandbox is refused at start: a real start failure, before any window.
    const child = spawn(electronPath, [resolve("."), "--no-sandbox", "--use-mock-keychain"], { env: env(root, "http://127.0.0.1:9"), stdio: ["ignore", "ignore", "pipe"] });
    let stderr = "";
    child.stderr.on("data", (chunk: Buffer) => { stderr += chunk.toString(); });
    const code = await new Promise<number | null>((done) => child.once("exit", done));
    expect(code).toBe(1);
    expect(stderr).toContain("could not start: Exp Desktop requires Chromium sandboxing");
    expect(await readFile(join(root, "app", "logs", "startup.log"), "utf8")).toMatch(/could not start: Exp Desktop requires Chromium sandboxing/);
  } finally { await rm(root, { recursive: true, force: true }); }
});

test("Crew settings: downloads ask where to save and open when done; hidden model families leave the pickers; a palette from the theme browser", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-shell-leftovers-"));
  const models = [...MODELS, ...["gpt-5.6-luna", "claude-fable-5.1"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }))];
  const gateway = await startFakeGateway([], models);
  const files = createServer((_request, response) => { response.writeHead(200, { "Content-Type": "application/octet-stream", "Content-Disposition": "attachment; filename=\"report.txt\"" }); response.end("hello"); });
  await new Promise<void>((done) => files.listen(0, "127.0.0.1", done));
  const port = (files.address() as { port: number }).port;
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway.baseUrl));
    await starterCrew(page);
    await openSettings(app);
    const panel = settings(page).getByRole("tabpanel");

    // Downloads: both switches by click; the save dialog picks the place and the finished file opens.
    await panel.getByRole("switch", { name: "Ask where to save each file" }).click();
    await panel.getByRole("switch", { name: "Open files when they finish" }).click();
    await expect(panel.getByRole("switch", { name: "Open files when they finish" })).toBeChecked();
    const target = join(root, "chosen-report.txt");
    await app.evaluate(({ dialog, shell }, path) => {
      const opened: string[] = [];
      (globalThis as { opened?: string[] }).opened = opened;
      dialog.showSaveDialogSync = (() => path) as never;
      shell.openPath = (async (file: string) => { opened.push(file); return ""; }) as never;
      shell.showItemInFolder = (() => {}) as never;
    }, target);
    await app.evaluate(({ BrowserWindow }, url) => BrowserWindow.getAllWindows()[0]!.webContents.downloadURL(url), `http://127.0.0.1:${port}/report`);
    await expect.poll(() => readFile(target, "utf8").catch(() => null)).toBe("hello");
    await expect.poll(() => app!.evaluate(() => (globalThis as { opened?: string[] }).opened ?? [])).toEqual([target]);

    // The theme browser: choosing Forest paints the window with it and marks it chosen.
    await panel.getByRole("button", { name: "Browse", exact: true }).click();
    const browser = page.getByRole("dialog", { name: "Themes" });
    await browser.getByRole("button", { name: "Forest" }).click();
    await expect(browser.getByRole("button", { name: "Forest" })).toHaveAttribute("aria-pressed", "true");
    await expect.poll(() => page.evaluate(() => document.documentElement.dataset.crewTheme)).toBe("custom");
    await expect.poll(() => page.evaluate(() => document.documentElement.style.getPropertyValue("--color-accent"))).toContain("#2f6b3c");
    await browser.getByRole("button", { name: "Done" }).click();

    // Model families: untick Claude in Models; the message box's model picker leaves it out.
    await settings(page).getByRole("tab", { name: /^Chat/ }).first().click();
    await settings(page).getByRole("tabpanel").getByRole("checkbox", { name: "Claude" }).click();
    await expect(settings(page).getByRole("tabpanel").getByRole("checkbox", { name: "Claude" })).not.toBeChecked();
    await page.keyboard.press("Escape");
    await expect(settings(page)).toHaveCount(0);
    await page.locator("main .model-trigger").last().click();
    await expect(page.getByRole("option", { name: /gpt-5\.6-luna/ })).toBeVisible();
    await expect(page.getByRole("option", { name: /claude-fable/ })).toHaveCount(0);
    await page.keyboard.press("Escape");
    const saved = JSON.parse(await readFile(join(await rosterPath(root), "..", "app-models", "app-models.json"), "utf8")) as { hiddenFamilies?: string[] };
    expect(saved.hiddenFamilies).toEqual(["claude"]);
  } finally {
    await app?.close(); await gateway.close(); files.close();
    await rm(root, { recursive: true, force: true });
  }
});

test("Crew pictures: a bot's picture is a file beside the roster, and it still shows after a restart", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-avatar-files-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway.baseUrl));
    await starterCrew(page);
    await page.evaluate(async (dataUrl) => {
      const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
      await window.desktop.crew.saveBot(nova.id, { name: nova.name, role: nova.role, personality: nova.personality, model: nova.model, color: nova.color, avatar: { kind: "image", dataUrl } });
    }, PNG);
    const nova = page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true });
    await expect(nova.locator("img")).toBeVisible();
    const roster = await rosterPath(root);
    const text = await readFile(roster, "utf8");
    expect(text).not.toContain("data:image");
    expect(text).toMatch(/"file":"[a-f0-9]{32}\.png"/);
    expect(await readdir(join(roster, "..", "avatars"))).toHaveLength(1);
    await app.close();
    ({ app, page } = await launch(root, gateway.baseUrl));
    await expect(page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).locator("img")).toBeVisible({ timeout: 20_000 });
  } finally {
    await app?.close(); await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});

test("Crew new profile (features shown as they become useful): the theme browser, downloads, model families and the health check are reachable in Settings", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-shell2-fresh-"));
  const models = [...MODELS, { id: "gpt-5.6-luna", object: "model", created: 0, owned_by: "exp" }];
  const gateway = await startFakeGateway([], models);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launch(root, gateway.baseUrl, true));
    await starterCrew(page);
    await openSettings(app);
    const panel = settings(page).getByRole("tabpanel");
    await expect(panel.getByRole("button", { name: "Browse", exact: true })).toBeVisible();
    await expect(panel.getByRole("switch", { name: "Ask where to save each file" })).toBeVisible();
    await settings(page).getByRole("tab", { name: /^Chat/ }).first().click();
    await expect(panel.getByRole("checkbox", { name: "GPT" })).toBeVisible();
    await settings(page).getByRole("tab", { name: "Help", exact: true }).click();
    await expect(panel.getByText("Health check", { exact: true })).toBeVisible();
  } finally {
    await app?.close(); await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});

test("Crew New: New chat finds a bot as you type and Enter opens it; a new channel named from the bots ticked", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page) => {
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await newFromMenu(page, "New chat");
    const to = page.getByRole("combobox", { name: "To" });
    await to.fill("or");
    await expect(page.getByRole("listbox", { name: "New chat" }).getByRole("option")).toHaveCount(1);
    await to.press("Enter");
    await expect(to).toHaveCount(0);
    await expect(page.locator("main > header")).toContainText("Orin");
    // Arrows move; Escape closes without opening anything.
    await newFromMenu(page, "New chat");
    await page.getByRole("combobox", { name: "To" }).press("Escape");
    await expect(page.getByRole("combobox", { name: "To" })).toHaveCount(0);

    await newFromMenu(page, "New channel");
    const dialog = page.getByRole("dialog", { name: "New channel" });
    await dialog.getByRole("checkbox", { name: /Wren/ }).uncheck();
    await expect(dialog.getByRole("textbox", { name: "Channel name" })).toHaveAttribute("placeholder", "Nova, Orin");
    await dialog.getByRole("button", { name: "Create channel" }).click();
    await expect(sidebar.getByRole("button", { name: "Nova, Orin", exact: true })).toBeVisible();
    const channel = await page.evaluate(async () => (await window.desktop.crew.roster()).channels.find((entry) => entry.name === "Nova, Orin")!);
    const bots = await page.evaluate(async () => (await window.desktop.crew.roster()).bots);
    expect([channel.leadId, ...channel.memberIds].map((id) => bots.find((bot) => bot.id === id)!.name).sort()).toEqual(["Nova", "Orin"]);
  });
});
