import { _electron as electron, expect, test, type ElectronApplication } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { idle, launchCrew, MODELS, userTexts, withCrew } from "./crew-chat-helpers.js";

test("Crew chat starters: Something else takes your own words and starts the chat, and the offer can be dismissed", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway) => {
    const starters = page.getByRole("region", { name: "Ways to start" });
    await expect(starters).toBeVisible();
    const offer = starters.getByLabel("Start your own way");
    await offer.getByRole("button", { name: "Something else: type your own answer" }).click();
    gateway.script([{ text: "Happy to plan the offsite." }]);
    await offer.getByRole("textbox", { name: "Your answer" }).fill("Plan our team offsite");
    await offer.getByRole("button", { name: "Send" }).click();
    await expect(page.getByText("Happy to plan the offsite.")).toBeVisible({ timeout: 30_000 });
    expect(userTexts(gateway.completions().at(-1)!).join(" ")).toContain("Plan our team offsite");
    await idle(page);

    // In a new thread the offer is there again, and Dismiss puts it away.
    await page.keyboard.press("ControlOrMeta+Shift+N");
    await expect(page.locator("main > header")).toContainText("New conversation");
    await starters.getByLabel("Start your own way").getByRole("button", { name: "Dismiss" }).click();
    await expect(starters.getByLabel("Start your own way")).toHaveCount(0);
  });
});

test("Crew status row: with no account the chat says why the bots cannot answer and offers Sign in", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-signin-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    ({ app } = await launchCrew(root, gateway));
    await app.close();
    // Reopened with no saved sign-in: the crew is there, its chat says why it cannot answer.
    await rm(join(root, "app", "login.enc"), { force: true });
    app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
      PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off" } });
    const page = await app.firstWindow();
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: /^Nova(,|$)/ }).first().click();
    const row = page.locator(".crew-status-row");
    await expect(row).toContainText("Sign in to connect your bots to their models.");
    await app.evaluate(({ shell }) => { shell.openExternal = async () => {}; });
    await row.getByRole("button", { name: "Sign in" }).click();
    await expect(row).toContainText("Finish signing in in your browser.");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
