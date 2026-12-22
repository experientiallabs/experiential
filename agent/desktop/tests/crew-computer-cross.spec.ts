import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { runPaletteCommand } from "./crew-helpers.js";
import { openBotSettings, openProfileTab } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp", supports_image_input: true }));

/** Crew on a simulated screen, with the starter crew, Nova's chat open. */
async function launch(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_COMPUTER: "stub" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  await page.getByRole("button", { name: "Create this crew" }).click();
  // The new crew opens its channel when it is made; open Nova after that, or the channel would replace it.
  await expect(page.getByRole("heading", { name: "Launch team is ready" })).toBeVisible();
  await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
  return { app, page };
}

async function send(page: Page, text: string): Promise<void> {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}

test("Computer across the app: starters, Bot's screen, routines, the Team map and the files a chat changed", async ({}, testInfo) => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-computer-cross-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));

    // Ways to start: no computer starter until Nova has a computer.
    const starters = page.getByRole("region", { name: "Ways to start" });
    await expect(starters.getByRole("button", { name: /^Research something/ })).toBeVisible();
    await expect(starters.getByRole("button", { name: /^Work on my computer/ })).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Bot's screen" })).toHaveCount(0);
    // Without a computer, Screen is a section of Nova's settings; with one, it is also a panel tab.
    await openBotSettings(page, "Screen");
    await page.getByRole("button", { name: /^Where Nova works:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: /^Private sandbox/ }).click();
    await expect(starters.getByRole("button", { name: /^Work on my computer/ })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("cross-starters-light.png") });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("cross-starters-dark.png") });
    await page.emulateMedia({ colorScheme: "light" });
    await starters.getByRole("button", { name: /^Work on my computer/ }).click();
    const input = page.getByRole("textbox", { name: "Message" });
    await expect(input).toHaveValue("On my computer, ");
    await expect(input).toBeFocused();
    await input.fill("");
    await starters.getByRole("button", { name: /^Automate a task/ }).click();
    await expect(input).toHaveValue("Every weekday morning, ");
    await input.fill("");

    await openProfileTab(page, "Screen");
    // Routines in the Screen tab: where they run, and the way to schedules.
    const routines = page.getByRole("region", { name: "Routines" });
    await expect(routines).toContainText("Nova has no scheduled tasks yet.");
    await expect(routines).toContainText("Runs on Nova's private desktop. A run never moves to another computer.");
    await expect(routines.getByRole("button", { name: "Create schedule" })).toBeVisible();
    await routines.getByRole("button", { name: "Open schedules" }).click();
    // Automations is a work view: its page opens filtered to Nova.
    const automations = page.getByRole("region", { name: "Automations" });
    await expect(automations).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(automations).toHaveCount(0);

    // Idle, the bot's screen lives in the panel (its Screen tab), not as a header button.
    await expect(page.getByRole("button", { name: "Bot's screen" })).toHaveCount(0);
    await openProfileTab(page, "Screen");
    await expect(page.getByRole("tab", { name: "Screen", selected: true })).toBeVisible();

    // Files written in this chat show in Nova's Library under "Changed in this chat".
    await openProfileTab(page, "Library");
    const changed = page.getByRole("region", { name: "Changed in this chat" });
    await expect(changed).toContainText("Files Nova makes or changes in this chat will show up here.");
    gateway.script([{ calls: [{ name: "write", arguments: { path: "plan.md", content: "# Plan" } }] }, { text: "Wrote the plan." }]);
    await send(page, "Write a plan");
    const review = page.getByRole("region", { name: "Tool approval" });
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Wrote the plan.")).toBeVisible({ timeout: 30_000 });
    await expect(changed.getByRole("button", { name: /plan\.md/ })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("cross-library-changed-light.png") });

    // The Team map shows Nova's screen on its card; bots without a computer show none.
    await runPaletteCommand(page, "Team map");
    const map = page.getByRole("dialog", { name: "Team map" });
    await expect(map.getByLabel("Nova's screen")).toBeVisible();
    await expect(map.getByLabel("Nova's screen")).toContainText("No picture yet");
    await expect(map.getByLabel("Orin's screen")).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("cross-map-light.png") });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("cross-map-dark.png") });
    await page.emulateMedia({ colorScheme: "light" });
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Computer across the app: a hand-off with a note, Watch while the bot works, saved steps with Forget", async ({}, testInfo) => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-computer-cross-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await openBotSettings(page, "Screen");
    await page.getByRole("button", { name: /^Where Nova works:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: /^This Mac/ }).click();
    await page.locator("aside.crew-settings").getByRole("region", { name: "Screen", exact: true }).getByRole("button", { name: "Turn on" }).click();
    await expect(page.locator("aside.crew-settings").getByRole("region", { name: "Screen", exact: true }).getByRole("button", { name: "Turn on" })).toHaveCount(0);

    // A hand-off: "Nova needs you", minutes left, the human-check warning; Skip with a note goes back to Nova.
    gateway.script([{ calls: [{ name: "request_hand_off", arguments: { kind: "check", reason: "Solve the picture check on the sign-in page" } }] }, { text: "I will try another way." }]);
    await send(page, "Sign in for me");
    const bar = page.getByRole("status", { name: "Nova needs you" });
    await expect(bar).toContainText("Solve the picture check on the sign-in page", { timeout: 30_000 });
    await expect(bar).toContainText("15 minutes left");
    await expect(bar).toContainText("This is a check for people.");
    await bar.getByRole("button", { name: "Add a note" }).click();
    await bar.getByRole("textbox", { name: "Note for the bot" }).fill("Use the backup account");
    await page.screenshot({ path: testInfo.outputPath("cross-handoff-light.png") });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("cross-handoff-dark.png") });
    await page.emulateMedia({ colorScheme: "light" });
    await bar.getByRole("button", { name: "Not now" }).click();
    await expect(page.getByText("I will try another way.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("Their note: Use the backup account");

    // Watch shows in the header while Nova uses this Mac.
    gateway.script([{ calls: [{ name: "computer_wait", arguments: { seconds: 4 } }] }, { text: "The page settled." }]);
    await send(page, "Wait for the page");
    const review = page.getByRole("region", { name: "Tool approval" });
    const status = page.getByRole("button", { name: "Computer use: Nova is using this Mac" });
    await expect(review.or(status)).toBeVisible({ timeout: 30_000 });
    if (await review.count()) await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(status).toBeVisible({ timeout: 30_000 });
    await page.screenshot({ path: testInfo.outputPath("cross-header-watch-light.png") });
    await status.click();
    await page.getByRole("menuitem", { name: "Watch" }).click();
    await expect(page.getByRole("dialog", { name: "Watching this Mac" })).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.getByText("The page settled.")).toBeVisible({ timeout: 30_000 });

    // Saved steps: the chip under the turn, then Forget.
    gateway.script([{ calls: [{ name: "computer_click", arguments: { x: 100, y: 50, target: "Archive button" } }] }, { text: "Archived." }]);
    await send(page, "Archive the thread");
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Archived.")).toBeVisible({ timeout: 30_000 });
    const steps = page.getByRole("region", { name: "Computer steps" }).last();
    // "Save these steps" is in the reply's menu; the name field opens in the steps card.
    const reply = steps.locator("xpath=ancestor::*[@data-message][1]");
    await reply.hover(); await reply.getByRole("button", { name: "More actions" }).click();
    await page.getByRole("menuitem", { name: "Save these steps" }).click();
    await steps.getByRole("textbox", { name: "Name for these steps" }).fill("Archive");
    await steps.getByRole("button", { name: "Save", exact: true }).click();
    const chip = steps.getByRole("status");
    await expect(chip).toContainText("Saved these steps · next time no AI");
    await page.screenshot({ path: testInfo.outputPath("cross-saved-chip-light.png") });
    // The same request later points Nova at the saved steps.
    gateway.script([{ text: "Repeating them." }]);
    await send(page, "archive the thread!");
    await expect(page.getByText("Repeating them.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("computer_run_steps");
    await chip.getByRole("button", { name: "Forget" }).click();
    await expect(chip).toContainText("Forgotten");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
