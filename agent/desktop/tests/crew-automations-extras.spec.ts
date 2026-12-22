import { expect, test } from "@playwright/test";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";
import { auto, botId, sidebar, snapshot, withAutoApp } from "./crew-auto-helpers.js";

test.setTimeout(180_000);
const region = (page: import("@playwright/test").Page) => page.getByRole("region", { name: "Automations" });

test("Crew automations: clicking a free time on the calendar opens a quick form that makes a one-off routine; More options opens the editor with its placement note (GP-19)", async () => {
  await withAutoApp(async ({ page }) => {
    await openWorkspaceEntry(page, "Automations");
    await region(page).getByRole("radio", { name: "Calendar" }).click();
    await region(page).getByRole("radio", { name: "Week", exact: true }).click();
    // The last day column of the week grid, at noon and at 6 PM (the grid is 24 hours tall).
    const grid = region(page).locator("div[role=presentation].border-s").last();
    const box = (await grid.boundingBox())!;
    await grid.click({ position: { x: box.width / 2, y: box.height / 2 } });
    const quick = page.getByRole("dialog", { name: /^New routine for / });
    await expect(quick).toBeVisible();
    await expect(quick.getByRole("button", { name: "Create" })).toBeDisabled();
    await quick.getByRole("textbox", { name: "Name" }).fill("Water the plants");
    await quick.getByRole("textbox", { name: "What should the bot do?" }).fill("Remind me to water the plants.");
    await quick.getByRole("button", { name: "Create" }).click();
    await expect(quick).toHaveCount(0);
    await expect(region(page).getByRole("complementary", { name: "Water the plants" })).toBeVisible();
    const made = (await snapshot(page)).automations.find((entry) => entry.name === "Water the plants")!;
    expect(made.schedule?.kind).toBe("once");
    expect(made.instructions).toBe("Remind me to water the plants.");

    await page.keyboard.press("Escape");
    await expect(region(page).getByRole("complementary", { name: "Water the plants" })).toHaveCount(0);
    await grid.click({ position: { x: box.width / 2, y: box.height * 0.75 } });
    await page.getByRole("dialog", { name: /^New routine for / }).getByRole("button", { name: "More options" }).click();
    const editor = page.getByRole("dialog", { name: "New automation" });
    await expect(editor).toBeVisible();
    await expect(editor.getByText("Runs on this computer while the app is open.", { exact: false })).toBeVisible();
  });
});

test("Crew automations: a bot whose routine did not finish says so in its sidebar row until you write to it (GP-19)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const nova = await botId(page, "Nova");
    await sidebar(page).getByRole("button", { name: "Wren", exact: true }).click();
    await auto(page, "save", null, { name: "Stretch", instructions: "Remind me to stretch.", chat: { kind: "bot", id: nova }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" });
    await openWorkspaceEntry(page, "Automations");
    await region(page).getByRole("button", { name: /^Stretch, / }).click();
    gateway.script(Array.from({ length: 6 }, () => ({ status: 400, error: "The request was not valid." })));
    await region(page).getByRole("complementary", { name: "Stretch" }).getByRole("button", { name: "Run now" }).click();
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("failed");
    await page.keyboard.press("Escape");
    const row = sidebar(page).locator(`[data-crew-row="bot:${nova}"]`);
    await expect(row).toContainText("\"Stretch\" didn't finish");

    gateway.script([{ text: "Here." }]);
    await row.click();
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("are you there?");
    await input.press("Enter");
    await expect(page.getByText("Here.")).toBeVisible({ timeout: 30_000 });
    await expect(row).not.toContainText("didn't finish");
  });
});

test("Crew automations: a bot's settings list its webhooks with their address and what it waits on; on battery the keep-awake switch says it waits for power (GP-19)", async () => {
  await withAutoApp(async ({ page }) => {
    const nova = await botId(page, "Nova");
    await auto(page, "save", null, { kind: "webhook", name: "Deploy hook", instructions: "Report the deploy.", chat: { kind: "bot", id: nova } });
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click({ button: "right" });
    await page.getByRole("menuitem", { name: /^Settings/ }).click();
    await openBotSettings(page, "Webhooks and waits");
    const section = page.locator("aside.crew-settings").getByRole("region", { name: "Webhooks", exact: true });
    await expect(section).toContainText("Deploy hook");
    await expect(section).toContainText(/http:\/\/127\.0\.0\.1:\d+\/hooks\//);
    await expect(page.locator("aside.crew-settings")).toContainText("Nothing to check back on.");
    await section.getByRole("button", { name: "Open" }).click();
    await expect(region(page).getByRole("complementary", { name: "Deploy hook" })).toBeVisible();

    await region(page).getByRole("button", { name: "More", exact: true }).first().click();
    await page.getByRole("menuitemcheckbox", { name: /Keep the computer awake/ }).click();
    await region(page).getByRole("button", { name: "More", exact: true }).first().click();
    await expect(page.getByRole("menuitemcheckbox", { name: /Keep the computer awake/ })).toContainText("Plug in to keep it awake");
  }, { EXP_CODE_CREW_TEST_BATTERY: "1" });
});

test("Crew automations: a new profile reaches a bot's Webhooks and waits from its settings search (GP-19)", async () => {
  await withAutoApp(async ({ page }) => {
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click({ button: "right" });
    await page.getByRole("menuitem", { name: /^Settings/ }).click();
    await openBotSettings(page, "Webhooks and waits");
    await expect(page.locator("aside.crew-settings")).toContainText("No webhook starts this bot's runs.");
  }, { EXP_CODE_DESKTOP_DISCOVERY: "on" });
});
