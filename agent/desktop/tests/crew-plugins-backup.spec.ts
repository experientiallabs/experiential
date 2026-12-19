import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { access, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openWorkspaceEntry } from "./crew-helpers.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const SHOTS = join(homedir(), ".explabs-ops", "desktop-ui", "parity", "built", "p8");

async function launchCrew(root: string, gateway: FakeGateway, ready: (page: Page) => Promise<void>): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await ready(page);
  return { app, page };
}

async function stubDialogs(app: ElectronApplication, paths: { save?: string; open?: string }) {
  await app.evaluate(({ dialog }, { save, open }) => {
    dialog.showSaveDialog = (async () => ({ canceled: !save, filePath: save })) as unknown as typeof dialog.showSaveDialog;
    dialog.showOpenDialog = (async () => ({ canceled: !open, filePaths: open ? [open] : [] })) as unknown as typeof dialog.showOpenDialog;
    dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as unknown as typeof dialog.showMessageBox;
  }, paths);
}

/** Light and dark at the default width and at the 780px minimum, into the parity screenshot folder. */
async function shots(app: ElectronApplication, page: Page, name: string) {
  await mkdir(SHOTS, { recursive: true });
  for (const width of [1220, 780]) {
    await app.evaluate(({ BrowserWindow }, w) => BrowserWindow.getAllWindows()[0]!.setSize(w, w === 780 ? 700 : 840), width);
    await page.waitForTimeout(150);
    const suffix = width === 780 ? "-780" : "";
    await page.screenshot({ path: join(SHOTS, `FG-${name}-light${suffix}.png`) });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: join(SHOTS, `FG-${name}-dark${suffix}.png`) });
    await page.emulateMedia({ colorScheme: "light" });
  }
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1220, 840));
}

async function put(root: string, path: string, text: string) {
  await mkdir(dirname(join(root, path)), { recursive: true });
  await writeFile(join(root, path), text);
}

async function openSettings(app: ElectronApplication, page: Page, tab: string) {
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
  await page.getByRole("dialog", { name: "Settings" }).getByRole("tab", { name: tab }).click();
  return page.getByRole("dialog", { name: "Settings" });
}

test("Crew plugins, AI app import, backup with a password, and restore after a wipe", async () => {
  test.setTimeout(240_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-fg-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    // A plugin folder, and other AI apps' skills and MCP servers in the throwaway home folder.
    const plugin = join(root, "writing-kit");
    await put(plugin, ".claude-plugin/plugin.json", JSON.stringify({ name: "Writing kit", version: "1.2.0", description: "Skills for drafting and reviewing text." }));
    await put(plugin, "skills/tidy/SKILL.md", "---\nname: tidy\ndescription: Tidy a draft before it goes out.\n---\n\nTidy the text.\n");
    await put(plugin, "skills/tidy/scripts/check.sh", "echo check");
    await put(plugin, "commands/review-draft.md", "---\ndescription: Review a draft line by line.\n---\nRead the draft twice.\n");
    await put(plugin, "agents/critic.md", "---\nname: critic\n---\nCriticize.");
    await put(plugin, "hooks/hooks.json", JSON.stringify({ hooks: { PreToolUse: [] } }));
    await put(plugin, ".mcp.json", JSON.stringify({ mcpServers: { docs: { url: "https://mcp.example.com/mcp" } } }));
    await put(root, ".claude/skills/essay/SKILL.md", "---\nname: essay\ndescription: Write a short essay.\n---\n\nWrite it.\n");
    await put(root, ".cursor/mcp.json", '{ "mcpServers": { "files": { "command": "npx", "args": ["-y", "files-mcp"] }, } }');

    let launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    let page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await expect(sidebar.getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
    const names = (await page.evaluate(async () => (await window.desktop.crew.roster()).bots.map((bot) => bot.name))).sort();
    expect(names.length).toBeGreaterThan(0);

    // Plugins: review shows what is added and what stays out; one skill on, the command off.
    await openWorkspaceEntry(page, "Plugins");
    const plugins = page.getByRole("region", { name: "Plugins", exact: true });
    await expect(plugins.getByText("A plugin folder brings skills")).toBeVisible();
    await stubDialogs(app, { open: plugin });
    await plugins.getByRole("button", { name: "Add plugin…" }).click();
    const review = page.getByRole("dialog", { name: "Add the plugin Writing kit?" });
    await expect(review.getByText("Will not be added: 1 other file beside its instructions.")).toBeVisible();
    await expect(review.getByText("PreToolUse")).toBeVisible();
    await expect(review.getByText("critic")).toBeVisible();
    await shots(app, page, "plugin-review");
    await review.getByRole("switch", { name: "Turn on tidy" }).check();
    await review.getByRole("button", { name: "Add plugin" }).click();
    const inspector = page.getByRole("dialog", { name: "Writing kit" });
    await expect(inspector.getByRole("switch", { name: "Use this plugin" })).toBeChecked();
    await expect.poll(() => access(join(root, "app", "skills", "tidy.md")).then(() => true, () => false)).toBe(true);
    await shots(app, page, "plugin-inspector");
    await inspector.getByRole("switch", { name: "review-draft on" }).click();
    await expect(inspector.getByRole("switch", { name: "review-draft on" })).toBeChecked();
    await expect.poll(() => access(join(root, "app", "skills", "review-draft.md")).then(() => true, () => false)).toBe(true);
    expect(await readFile(join(root, "app", "skills", "review-draft.md"), "utf8")).toContain("disable-model-invocation: true");
    await inspector.getByRole("switch", { name: "Use this plugin" }).click();
    await expect(inspector.getByRole("switch", { name: "Use this plugin" })).not.toBeChecked();
    await expect.poll(() => access(join(root, "app", "skills", "tidy.md")).then(() => true, () => false)).toBe(false);
    await inspector.getByRole("switch", { name: "Use this plugin" }).click();
    await expect(inspector.getByRole("switch", { name: "Use this plugin" })).toBeChecked();
    await inspector.getByRole("button", { name: "Back" }).click();
    await expect(plugins.getByRole("button", { name: /Writing kit/ })).toBeVisible();
    await shots(app, page, "plugins-list");
    await plugins.getByRole("button", { name: "Back to Workspace" }).click();
    await page.keyboard.press("Escape");

    // Other AI apps: found by app, brought in; skills copied, servers switched off.
    let settings = await openSettings(app, page, "Plugins and imports");
    await expect(settings.getByText("Writing kit")).toBeVisible();
    await settings.getByRole("button", { name: "Look…" }).click();
    await expect(settings.getByRole("region", { name: "Claude Code" }).getByText("essay")).toBeVisible();
    await expect(settings.getByRole("region", { name: "Cursor" }).getByText("files", { exact: true })).toBeVisible();
    await shots(app, page, "ai-apps");
    await settings.getByRole("button", { name: "Bring them in" }).click();
    await expect(settings.getByText(/^Brought in 1 skill/)).toBeVisible();
    expect(await readFile(join(root, "app", "skills", "essay.md"), "utf8")).toContain("Write it.");

    // Storage.
    await settings.getByRole("tab", { name: "Privacy and data" }).click();
    await expect(settings.getByText("used by Crew")).toBeVisible();
    await expect(settings.getByRole("region", { name: "What uses the space" }).getByText(names[0]!)).toBeVisible();
    await shots(app, page, "storage");

    // Backup with a password.
    await settings.getByRole("tab", { name: "Privacy and data" }).click();
    await settings.getByRole("button", { name: "Export…" }).click();
    const file = join(root, "crew.crewbackup");
    await stubDialogs(app, { save: file });
    await settings.getByLabel("Password (optional)").fill("tangerine-42");
    await settings.getByLabel("Password again").fill("tangerine-42");
    await shots(app, page, "backup-export");
    await settings.getByRole("button", { name: "Save backup…" }).click();
    await expect(settings.getByText("Backup saved.")).toBeVisible();
    expect((await readFile(file)).includes(Buffer.from("Tidy the text"))).toBe(false);
    await app.close(); app = undefined;

    // Wipe the Crew profile, then restore the backup.
    await rm(join(root, "app", "crew"), { recursive: true, force: true });
    await rm(join(root, "app", "skills"), { recursive: true, force: true });
    launched = await launchCrew(root, gateway, (next) => expect(next.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app; page = launched.page;
    settings = await openSettings(app, page, "Privacy and data");
    await stubDialogs(app, { open: file });
    await settings.getByRole("button", { name: "Choose file…" }).click();
    await settings.getByLabel("Password", { exact: true }).fill("wrong-password");
    await settings.getByRole("button", { name: "Unlock" }).click();
    await expect(settings.getByRole("alert")).toContainText("password is wrong");
    await settings.getByLabel("Password", { exact: true }).fill("tangerine-42");
    await settings.getByRole("button", { name: "Unlock" }).click();
    await expect(settings.getByText(`${names.length} bot${names.length === 1 ? "" : "s"}:`, { exact: false })).toBeVisible();
    await shots(app, page, "backup-restore");
    await settings.getByRole("button", { name: "Replace on restart" }).click();
    await expect(settings.getByText("A restore waits for a restart")).toBeVisible();
    await shots(app, page, "backup-pending");
    await app.close(); app = undefined;

    launched = await launchCrew(root, gateway, (next) => expect(next.getByRole("navigation", { name: "Crew" }).getByText(names[0]!, { exact: true })).toBeVisible());
    app = launched.app; page = launched.page;
    expect((await page.evaluate(async () => (await window.desktop.crew.roster()).bots.map((bot) => bot.name))).sort()).toEqual(names);
    expect(await readFile(join(root, "app", "skills", "essay.md"), "utf8")).toContain("Write it.");
    settings = await openSettings(app, page, "Privacy and data");
    await expect(settings.getByText("Backup restored")).toBeVisible();
    await shots(app, page, "backup-restored");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
