import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { execFile } from "node:child_process";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { createRequire } from "node:module";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const CLI = resolve("../dist/cli.js");
const SHOTS = join(homedir(), ".explabs-ops", "desktop-ui", "parity", "built", "p8");

async function launchCrew(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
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
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  return { app, page };
}

/** Pairing questions are native sheets: answer them in order and keep what they said. */
async function answerQuestions(app: ElectronApplication, answers: number[]): Promise<void> {
  await app.evaluate(({ dialog }, queue) => {
    const asked: { message: string; detail: string }[] = [];
    (globalThis as { asked?: typeof asked }).asked = asked;
    dialog.showMessageBox = (async (_window: unknown, options: { message: string; detail: string }) => {
      asked.push({ message: options.message, detail: options.detail });
      return { response: queue.shift() ?? 0, checkboxChecked: false };
    }) as unknown as typeof dialog.showMessageBox;
  }, answers);
}
const asked = (app: ElectronApplication) => app.evaluate(() => (globalThis as { asked?: { message: string; detail: string }[] }).asked ?? []);

function cli(root: string, args: string[], env: NodeJS.ProcessEnv = {}): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((done) => {
    execFile(process.execPath, [CLI, "crew", ...args], { env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_CREW_KEYCHAIN: "off", ...env }, timeout: 90_000 },
      (error, stdout, stderr) => done({ code: error ? (typeof error.code === "number" ? error.code : 1) : 0, stdout, stderr }));
  });
}

async function shots(app: ElectronApplication, page: Page, name: string) {
  await mkdir(SHOTS, { recursive: true });
  for (const width of [1220, 780]) {
    await app.evaluate(({ BrowserWindow }, size) => BrowserWindow.getAllWindows()[0]!.setSize(size, 840), width);
    await page.waitForTimeout(150);
    const suffix = width === 780 ? "-780" : "";
    await page.emulateMedia({ colorScheme: "light" });
    await page.screenshot({ path: join(SHOTS, `C1-${name}-light${suffix}.png`) });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: join(SHOTS, `C1-${name}-dark${suffix}.png`) });
  }
  await page.emulateMedia({ colorScheme: "light" });
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1220, 840));
}

test("Crew control: a program pairs in the window, keys are scoped and revocable, and paused bots refuse work", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-control-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    await page.getByRole("button", { name: "Create this crew" }).click();
    await expect(page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Launch team", exact: true })).toBeVisible();

    // No key: exit 4. A denied request: exit 5. Allowed as read-only: it reads, but cannot send.
    expect((await cli(root, ["list"])).code).toBe(4);
    await answerQuestions(app, [0, 1, 1]);
    const denied = await cli(root, ["login", "--name", "nightly script"]);
    expect(denied.code).toBe(5);
    expect(denied.stderr).toContain("denied");
    expect(await cli(root, ["login", "--name", "nightly script", "--scope", "read"])).toMatchObject({ code: 0 });
    const question = (await asked(app))[1]!;
    expect(question.message).toBe("Allow nightly script to control your Crew?");
    expect(question.detail).toMatch(/Process \d+/);
    expect((await cli(root, ["bots"])).stdout).toContain("Nova");
    const refused = await cli(root, ["send", "Nova", "hi"]);
    expect(refused.code).toBe(5);
    expect(refused.stderr).toContain("may only read");

    // A control key: pause Nova, and the window refuses to send to it too.
    expect(await cli(root, ["login", "--name", "my terminal"])).toMatchObject({ code: 0 });
    expect((await cli(root, ["bots", "pause", "Nova", "Orin"])).code).toBe(2);
    expect(await cli(root, ["bots", "pause", "Nova"])).toMatchObject({ code: 0, stdout: "Paused Nova.\n" });
    expect((await cli(root, ["send", "Nova", "hi"])).code).toBe(5);
    const status = await cli(root, ["status"]);
    expect(status.stdout).toMatch(/Nova\s+paused/);
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: /^Nova(,|$)/ }).click();
    await page.getByRole("textbox").last().fill("Are you there?");
    await page.keyboard.press("Enter");
    await expect(page.getByText(/Nova is paused/).first()).toBeVisible();

    // Settings, Sharing: the keys, a new key shown once, and Resume.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await page.getByRole("dialog", { name: "Settings" }).getByRole("tab", { name: "Sharing" }).click();
    const keys = page.getByRole("region", { name: "Command line access" });
    await expect(keys.getByText("my terminal")).toBeVisible();
    // Logging in again ended the read key it replaced.
    await expect(keys.getByText("nightly script")).toHaveCount(0);
    await page.getByLabel("Key name").fill("CI");
    await page.getByRole("button", { name: "New key" }).click();
    await expect(page.getByLabel("New key", { exact: true })).toContainText("ect_");
    await page.getByRole("region", { name: "Command line access" }).scrollIntoViewIfNeeded();
    await shots(app, page, "settings-access");
    await page.getByRole("button", { name: "Done", exact: true }).click();
    await expect(keys.getByText("CI", { exact: true })).toBeVisible();
    await page.getByRole("button", { name: "Revoke CI" }).click();
    await expect(keys.getByText("CI", { exact: true })).toHaveCount(0);
    await page.getByRole("button", { name: "Resume Nova" }).click();
    await expect(page.getByRole("button", { name: "Resume Nova" })).toHaveCount(0);
    gateway.script([{ text: "Back at work." }]);
    expect(await cli(root, ["run", "Nova", "status?", "--timeout", "60s"])).toMatchObject({ code: 0, stdout: "Back at work.\n" });

    // A bot's shell never uses the saved key; the app refuses a bot it was not told to trust.
    const inBot = await cli(root, ["list"], { EXP_CODE_CREW_BOT_ID: "nobody", EXP_CODE_CREW_RUN_ID: "nope" });
    expect(inBot.code).toBe(5);
    expect(inBot.stderr).toContain("allow-control");

    // Events, doctor, backups and token management.
    const events = await cli(root, ["events", "--since", "0", "--jsonl", "--until-settled"]);
    expect(events.stdout).toContain('"kind":"run.ended"');
    expect((await cli(root, ["doctor"])).code).toBe(0);
    const backups = await cli(root, ["config", "backups", "--json"]);
    expect(JSON.parse(backups.stdout).backups.length).toBeGreaterThan(0);
    expect((await cli(root, ["token", "list"])).stdout).toContain("my terminal");
    expect(await cli(root, ["logout"])).toMatchObject({ code: 0 });
    expect((await cli(root, ["list"])).code).toBe(4);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew control: exp-code crew serve runs the app without a window for the CLI", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-serve-"));
  const electronPath = createRequire(import.meta.url)("electron") as unknown as string;
  const env = { EXP_CODE_DESKTOP_EXECUTABLE: process.env.EXP_DESKTOP_EXECUTABLE ?? electronPath, ...(process.env.EXP_DESKTOP_EXECUTABLE ? {} : { EXP_CODE_DESKTOP_APP: resolve(".") }), TMPDIR: tmpdir(),
    ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}) };
  try {
    const started = await cli(root, ["serve"], env);
    expect(started.stderr).toBe("");
    expect(started).toMatchObject({ code: 0 });
    expect(started.stdout).toMatch(/serving without a window \(pid \d+\)/);
    // The key serve saved works; nobody else can pair.
    expect(await cli(root, ["bots"])).toMatchObject({ code: 0, stdout: "No bots yet.\n" });
    expect((await cli(root, ["whoami"])).stdout).toContain("(no window)");
    const other = await cli(root, ["login"], { EXP_CODE_HOME: join(root, "other") });
    expect(other.code).toBe(5);
    expect(other.stderr).toContain("without a window");
    expect((await cli(root, ["serve"], env)).code).toBe(6);
    expect(await cli(root, ["serve", "--stop"])).toMatchObject({ code: 0 });
    expect((await cli(root, ["bots"])).code).toBe(5);
  } finally {
    await cli(root, ["serve", "--stop"]);
    await rm(root, { recursive: true, force: true });
  }
});
