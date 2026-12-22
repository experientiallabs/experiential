import { _electron as electron, expect, type ElectronApplication, type Locator, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

/** Launches Crew with the starter crew and Nova's chat open, for the chat surface's tests. */
export const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
export type Message = { role: string; content: unknown };
export const messagesOf = (body: Record<string, unknown>) => body.messages as Message[];
export const userTexts = (body: Record<string, unknown>) => messagesOf(body).filter((message) => message.role === "user").map((message) => JSON.stringify(message.content));

export async function launchCrew(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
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
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  await page.getByRole("button", { name: "Create this crew" }).click();
  // The new crew opens its channel when it is made; open Nova after that, or the channel would replace it.
  await expect(page.getByRole("heading", { name: "Launch team is ready" })).toBeVisible();
  await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Say hi to Nova" })).toBeVisible();
  return { app, page };
}

export async function withCrew(run: (page: Page, gateway: FakeGateway, app: ElectronApplication) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-chat-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const errors: string[] = []; launched.page.on("pageerror", (error) => errors.push(error.message));
    await run(launched.page, gateway, app);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close();
    if (process.env.KEEP_CREW_ROOT) console.log(`kept ${root}`); else await rm(root, { recursive: true, force: true });
  }
}

export const box = (page: Page) => page.getByRole("textbox", { name: "Message" });
export const idle = (page: Page) => expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0, { timeout: 30_000 });
export async function say(page: Page, text: string) {
  await box(page).fill(text);
  await box(page).press("Enter");
}


/**
 * Picks `item` from the message box's "+" menu, where every composer accessory lives (attach,
 * dictation, approvals, where the chat works, ...); with `choice`, opens its submenu and picks that.
 */
export async function composerAction(page: Page, item: string | RegExp, choice?: string | RegExp): Promise<void> {
  await page.getByRole("button", { name: "Add", exact: true }).first().click();
  const row = (scope: Locator, name: string | RegExp) => scope.getByRole("menuitem", { name }).or(scope.getByRole("menuitemcheckbox", { name }));
  await row(page.getByRole("menu", { name: "Add", exact: true }).first(), item).first().click();
  if (choice !== undefined) await row(page.getByRole("menu").last(), choice).first().click();
}
