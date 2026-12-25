import { _electron as electron, expect, test, type ElectronApplication, type Locator, type Page } from "@playwright/test";
import { mkdir, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import type { FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { sha, TEST_BOT_APP } from "./setup-helpers.js";

/** What a screen is: the open dialogs by name, else the main heading. Two steps on one screen count once. */
async function screenOf(page: Page): Promise<string> {
  return page.evaluate(() => {
    const visible = (element: Element) => (element as HTMLElement).offsetParent !== null || getComputedStyle(element).position === "fixed";
    const named = (element: Element) => element.getAttribute("aria-label")
      ?? (element.getAttribute("aria-labelledby") ? document.getElementById(element.getAttribute("aria-labelledby")!)?.textContent : "") ?? "";
    const dialogs = [...document.querySelectorAll("dialog[open], [role=dialog]")].filter(visible).map(named).filter(Boolean);
    if (dialogs.length) return `dialog:${dialogs.join("|")}`;
    const heading = [...document.querySelectorAll("h1, h2")].find(visible);
    return `page:${heading?.textContent?.trim() ?? ""}`;
  });
}

/**
 * One person's walk through the app: every click and typed field is counted, every new screen is
 * counted and (with ONBOARD_SHOTS set) photographed, so a spec can hold the path to a budget.
 */
export class Walk {
  clicks = 0;
  fields = 0;
  screens: string[] = [];
  readonly started = Date.now();
  private shot = 0;
  constructor(readonly page: Page, readonly app: ElectronApplication, readonly name: string) {}

  /** Records the screen now on show, if it is new, with its picture. */
  async look(label = ""): Promise<void> {
    await this.page.waitForTimeout(120);
    const screen = await screenOf(this.page);
    if (this.screens.at(-1) !== screen) this.screens.push(screen);
    await this.photo(label || screen.replace(/^\w+:/, ""));
  }
  async click(target: Locator, label = ""): Promise<void> {
    await target.click();
    this.clicks += 1;
    await this.look(label);
  }
  async fill(target: Locator, text: string, label = ""): Promise<void> {
    await target.fill(text);
    this.fields += 1;
    if (label) await this.photo(label);
  }
  async press(target: Locator, key: string, label = ""): Promise<void> {
    await target.press(key);
    this.clicks += 1;
    await this.look(label);
  }
  /** Seconds since the walk began (scripted: waits for replies are real, reading time is not). */
  get seconds(): number { return Math.round((Date.now() - this.started) / 100) / 10; }

  async photo(label: string): Promise<void> {
    const folder = process.env.ONBOARD_SHOTS;
    if (!folder) return;
    const dir = join(folder, this.name);
    await mkdir(dir, { recursive: true });
    this.shot += 1;
    const file = `${String(this.shot).padStart(2, "0")}-${label.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 40)}`;
    await this.page.screenshot({ path: join(dir, `${file}.png`) });
    if (process.env.ONBOARD_DARK) {
      await this.app.evaluate(({ nativeTheme }) => { nativeTheme.themeSource = "dark"; });
      await this.page.emulateMedia({ colorScheme: "dark" });
      await this.page.waitForTimeout(120);
      await this.page.screenshot({ path: join(dir, `${file}-dark.png`) });
      await this.app.evaluate(({ nativeTheme }) => { nativeTheme.themeSource = "system"; });
      await this.page.emulateMedia({ colorScheme: null });
    }
  }
  /** The walk's totals, written next to its pictures. */
  async summary(extra: Record<string, unknown> = {}): Promise<{ clicks: number; fields: number; screens: number; seconds: number }> {
    const result = { clicks: this.clicks, fields: this.fields, screens: this.screens.length, seconds: this.seconds };
    const folder = process.env.ONBOARD_SHOTS;
    if (folder) {
      await mkdir(join(folder, this.name), { recursive: true });
      await writeFile(join(folder, this.name, "walk.json"), JSON.stringify({ ...result, path: this.screens, ...extra }, null, 2));
    }
    return result;
  }
}

/** Opens Exp Desktop on a throwaway home as a brand-new person: setup on, the staged features on, signed in unless asked not to be. */
export async function launchFirstRun(root: string, gateway: FakeGateway, variant: "classic" | "crew", options: { signedIn?: boolean; env?: Record<string, string> } = {}): Promise<{ app: ElectronApplication; page: Page }> {
  const signedIn = options.signedIn ?? true;
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_NOTIFICATIONS: "record", EXP_CODE_DESKTOP_DISCOVERY: "on",
      EXP_CODE_SETUP_TEST_BOT_APPS: JSON.stringify([{ id: "test-bot-app", reader: "fullFolder", folders: [{ under: "home", nameSha256: sha(TEST_BOT_APP) }] }]),
      ...(variant === "crew" ? { EXP_CODE_DESKTOP_VARIANT: "crew" } : {}), ...options.env },
  });
  await app.evaluate(({ shell }) => {
    const state = globalThis as unknown as { approvalUrls: string[] };
    state.approvalUrls = [];
    shell.openExternal = async (url) => { if (new URL(url).pathname === "/cli/auth") state.approvalUrls.push(url); };
  });
  await installTestEncryption(app, root, saved ?? (signedIn ? encryptTestCredentials({ hostedKey: "xpl_walk_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }) : null));
  // The main process's own output, kept for a launch that does not reach its first screen.
  const log: string[] = [];
  app.process().stdout?.on("data", (chunk: Buffer) => log.push(chunk.toString()));
  app.process().stderr?.on("data", (chunk: Buffer) => log.push(chunk.toString()));
  const page = await app.firstWindow();
  if (signedIn || saved) await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  // A first run lands on "How do you want to start?"; one that does not within 30 s leaves a picture and the main log.
  if (signedIn && !saved && options.env?.EXP_CODE_DESKTOP_ONBOARDING !== "off") {
    try { await expect(page.getByRole("dialog", { name: "How do you want to start?" })).toBeVisible({ timeout: 30_000 }); }
    catch (error) {
      const info = test.info();
      await page.screenshot({ path: info.outputPath("launch-timeout.png"), timeout: 5_000 }).catch(() => {});
      await writeFile(info.outputPath("launch-timeout-main.log"), log.join("")).catch(() => {});
      await info.attach("launch-timeout-main.log", { body: log.join(""), contentType: "text/plain" }).catch(() => {});
      throw error;
    }
  }
  return { app, page };
}

/** Approves the browser sign-in the app just opened, as the website would after the person clicks Approve. */
export async function approveSignIn(app: ElectronApplication, key = "xpl_walk_signed_in"): Promise<void> {
  await expect.poll(() => app.evaluate(() => (globalThis as unknown as { approvalUrls: string[] }).approvalUrls.length)).toBeGreaterThan(0);
  const url = new URL(await app.evaluate(() => (globalThis as unknown as { approvalUrls: string[] }).approvalUrls.at(-1)!));
  const callback = new URL(`http://127.0.0.1:${url.searchParams.get("port")}/callback`);
  callback.searchParams.set("state", url.searchParams.get("state")!);
  callback.searchParams.set("token", key);
  callback.searchParams.set("account_email", "walk@example.test");
  await fetch(callback);
}
