import { _electron as electron, expect, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import type { AutomationsSnapshot } from "../src/main/crew/automations/types.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { MODELS } from "./crew-helpers.js";

/** One Crew window on the automations test clock, the starter crew made, banners recorded. */
export interface AutoApp { app: ElectronApplication; page: Page; gateway: FakeGateway; root: string; errors: string[] }

/** Launches Crew on `root` (its data stays there between launches) on the automations test clock. */
export async function launchAuto(root: string, gateway: FakeGateway, env: Record<string, string> = {}): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_NOTIFICATIONS: "record", EXP_CODE_CREW_TEST_CLOCK: "1", TZ: "UTC", ...env },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}

export async function withAutoApp(work: (ctx: AutoApp) => Promise<void>, env: Record<string, string> = {}, before?: (root: string) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-autofix-"));
  await before?.(root);
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchAuto(root, gateway, env);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    if (env.EXP_CODE_DESKTOP_ONBOARDING !== "on") {
      await page.getByRole("button", { name: "Create this crew" }).click();
      await expect(sidebar(page).getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
    }
    await work({ app, page, gateway, root, errors });
  } finally {
    await app?.close().catch(() => {}); await gateway.close(); await rm(root, { recursive: true, force: true }).catch(() => {});
  }
}

export const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
export const invoke = <T>(page: Page, feature: string, name: string, ...args: unknown[]) =>
  page.evaluate(([feature, name, args]) => window.desktop.crew.invoke(feature as string, name as string, ...(args as unknown[])), [feature, name, args] as const) as Promise<T>;
export const auto = <T>(page: Page, name: string, ...args: unknown[]) => invoke<T>(page, "automations", name, ...args);
export const snapshot = (page: Page) => auto<AutomationsSnapshot>(page, "snapshot");
export async function botId(page: Page, name: string): Promise<string> {
  const roster = await page.evaluate(() => window.desktop.crew.roster());
  return roster.bots.find((bot) => bot.name === name)!.id;
}
export const clipboard = (app: ElectronApplication) => app.evaluate(({ clipboard }) => clipboard.readText());
export const clearClipboard = (app: ElectronApplication) => app.evaluate(({ clipboard }) => clipboard.clear());
export const setFocused = (app: ElectronApplication, focused: boolean) => app.evaluate(({ BrowserWindow }, value) => {
  const window = BrowserWindow.getAllWindows()[0]!;
  window.isFocused = () => value;
  window.emit(value ? "focus" : "blur");
}, focused);
export const banners = (app: ElectronApplication) => app.evaluate(() => (((globalThis as Record<string, unknown>).__crewBanners ?? []) as { title: string; body: string }[]).map(({ title, body }) => ({ title, body })));
export const feed = (page: Page) => invoke<{ kind: string; title: string; body: string; chat?: { id: string } }[]>(page, "shell", "feed");
