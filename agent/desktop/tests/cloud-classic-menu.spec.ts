/** A classic cloud session's menu: Keep on, schedules, Rename, Usage, Turn off and on, Delete. */
import { expect, test, type Page } from "@playwright/test";
import { agentNamed, chat, chooseRepeat, cloudMenu, cloudMenuItem, composerBox, createAgent, sendCloud, withCloud } from "./cloud-helpers.js";
import type { FakeCloudAgents } from "../../src/testing/fake-cloud-agents.js";

const NAME = "Digest";
const id = (cloud: FakeCloudAgents) => agentNamed(cloud, NAME).agentId;
const patches = (cloud: FakeCloudAgents) => cloud.calls("PATCH", `/api/cloud-agents/${id(cloud)}`).map((call) => call.body);
const bar = (page: Page) => chat(page).locator(".cloud-bar");
const row = (page: Page, name = NAME) => page.getByTestId("cloud-sidebar").getByRole("button", { name: new RegExp(`^${name}, cloud session`) });

async function open(page: Page): Promise<void> {
  await row(page).click();
  await expect(chat(page).getByTestId("cloud-empty")).toBeVisible();
}

test("classic menu: Keep on toggles, and Turn off / Turn on change the state and the message box", async () => {
  await withCloud({ variant: "classic", before: async (cloud) => { await createAgent(cloud, { name: NAME }); } }, async ({ page, cloud }) => {
    await open(page);
    // Kept on is a running machine's state: the first message starts it.
    await sendCloud(page, "wake");
    await expect(chat(page).getByText("Done: wake")).toBeVisible({ timeout: 15_000 });
    await expect(bar(page)).toContainText("Running");
    const menu = await cloudMenu(page, NAME);
    await expect(menu.getByRole("menuitemcheckbox", { name: /^Keep on/ })).toHaveAttribute("aria-checked", "false");
    // Container time is free here, so the hint says only that it never sleeps.
    await expect(menu.getByRole("menuitemcheckbox", { name: /^Keep on/ })).toContainText("Never sleeps");
    await menu.getByRole("menuitemcheckbox", { name: /^Keep on/ }).click();
    await expect(bar(page)).toContainText("Kept on");
    await expect(row(page)).toHaveAccessibleName(`${NAME}, cloud session, Kept on`);
    await expect(await cloudMenu(page, NAME).then((again) => again.getByRole("menuitemcheckbox", { name: /^Keep on/ }))).toHaveAttribute("aria-checked", "true");
    await page.keyboard.press("Escape");
    await cloudMenuItem(page, NAME, /^Keep on/);
    await expect(bar(page)).toContainText("Running");
    expect(patches(cloud)).toEqual([{ keepOn: true }, { keepOn: false }]);

    await cloudMenuItem(page, NAME, "Turn off");
    await expect(bar(page)).toContainText("Turned off");
    await expect(composerBox(page)).toHaveAttribute("placeholder", "Turned off. Turn it on to send a message");
    await composerBox(page).fill("hello");
    await expect(page.getByTestId("cloud-composer").getByRole("button", { name: /Send/ }).first()).toBeDisabled();
    await cloudMenuItem(page, NAME, "Turn on");
    await expect(bar(page)).toContainText("Sleeping");
    expect(patches(cloud).slice(2)).toEqual([{ desired: "stopped" }, { desired: "running" }]);
    await composerBox(page).press("Enter");
    await expect(chat(page).getByText("Done: hello")).toBeVisible({ timeout: 15_000 });
    await expect(bar(page)).toContainText("Running");
  });
});

test("classic menu: Schedule saves an interval, then a cron, says when a slot was skipped, and Remove schedule clears it", async () => {
  await withCloud({ variant: "classic", before: async (cloud) => { await createAgent(cloud, { name: NAME }); } }, async ({ page, cloud }) => {
    await open(page);
    await expect(chat(page).getByTestId("cloud-next-run")).toHaveCount(0);
    await cloudMenuItem(page, NAME, "Schedule…");
    let dialog = page.getByRole("dialog", { name: `Schedule for ${NAME}` });
    await expect(dialog.getByTestId("cloud-schedule-status")).toHaveCount(0);
    await dialog.getByRole("button", { name: "Save" }).click();
    await expect(dialog.getByRole("alert")).toHaveText("Say what each run should ask.");
    await dialog.getByLabel("Each run asks").fill("Check for new issues");
    await chooseRepeat(page, dialog, "Every few minutes");
    await dialog.getByLabel("Every (minutes)").fill("30");
    await dialog.getByRole("button", { name: "Save" }).click();
    await expect(dialog).toHaveCount(0);
    await expect(chat(page).getByTestId("cloud-next-run")).toHaveText(/^Next run /);
    await expect(chat(page).getByTestId("cloud-next-run")).toHaveAttribute("title", "Every 30 minutes");
    expect(patches(cloud).at(-1)).toEqual({ schedule: { intervalSeconds: 1800, prompt: "Check for new issues", enabled: true } });

    // The saved schedule opens as Edit schedule, with its next run.
    await cloudMenuItem(page, NAME, "Edit schedule…");
    dialog = page.getByRole("dialog", { name: `Schedule for ${NAME}` });
    await expect(dialog.getByTestId("cloud-schedule-status")).toContainText("Next run");
    await expect(dialog.getByLabel("Each run asks")).toHaveValue("Check for new issues");
    await expect(dialog.getByRole("button", { name: "Repeat: Every few minutes" })).toBeVisible();
    await chooseRepeat(page, dialog, "Custom (cron)");
    await dialog.getByLabel("Cron (minute hour day month weekday)").fill("15 6 * * 1,3");
    await dialog.getByRole("button", { name: "Save" }).click();
    await expect(dialog).toHaveCount(0);
    const zone = await page.evaluate(() => Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC");
    expect(patches(cloud).at(-1)).toEqual({ schedule: { cron: "15 6 * * 1,3", timezone: zone, prompt: "Check for new issues", enabled: true } });
    await expect(chat(page).getByTestId("cloud-next-run")).toHaveText(/^Next run /);
    await expect(chat(page).getByTestId("cloud-next-run")).toHaveAttribute("title", `15 6 * * 1,3 (${zone})`);

    // A slot that came due while a turn was still working is skipped, and the dialog says so.
    cloud.scriptNextRun(id(cloud), [{ type: "text", delta: "Busy. " }, { hold: true }]);
    await sendCloud(page, "keep busy");
    await expect(chat(page).getByText("Busy.")).toBeVisible({ timeout: 15_000 });
    expect(cloud.fireSchedule(id(cloud))).toBeNull();
    cloud.release(id(cloud));
    await expect(page.getByTestId("cloud-composer").getByRole("button", { name: "Stop", exact: true })).toHaveCount(0, { timeout: 15_000 });
    // A skipped slot is what the bar says, with the schedule and that last run in its tooltip.
    await expect(chat(page).getByTestId("cloud-next-run")).toHaveText(/^Skipped .+: still working on the previous turn$/, { timeout: 15_000 });
    await expect(chat(page).getByTestId("cloud-next-run")).toHaveAttribute("title", new RegExp(`^15 6 \\* \\* 1,3 \\(${zone}\\)\nSkipped .+: still working on the previous turn$`));
    await cloudMenuItem(page, NAME, "Edit schedule…");
    dialog = page.getByRole("dialog", { name: `Schedule for ${NAME}` });
    await expect(dialog.locator('[data-cloud-outcome="skipped_busy"]')).toHaveText(/^Skipped .+: still working on the previous turn$/);

    // Turned off in the dialog (the bar keeps saying the skipped slot, which outranks it); then removed.
    await dialog.getByRole("switch", { name: "Schedule on" }).uncheck();
    await dialog.getByRole("button", { name: "Save" }).click();
    await expect(dialog).toHaveCount(0);
    expect((patches(cloud).at(-1) as { schedule: { enabled: boolean } }).schedule.enabled).toBe(false);
    await cloudMenuItem(page, NAME, "Edit schedule…");
    dialog = page.getByRole("dialog", { name: `Schedule for ${NAME}` });
    await expect(dialog.getByTestId("cloud-schedule-status")).toContainText("No run planned while the schedule is off");
    await expect(dialog.getByRole("switch", { name: "Schedule on" })).not.toBeChecked();
    await dialog.getByRole("button", { name: "Remove schedule" }).click();
    await expect(dialog).toHaveCount(0);
    await expect(chat(page).getByTestId("cloud-next-run")).toHaveCount(0);
    expect(patches(cloud).at(-1)).toEqual({ schedule: null });
    await expect((await cloudMenu(page, NAME)).getByRole("menuitem", { name: "Schedule…" })).toBeVisible();
  });
});

test("classic menu: Rename updates the sidebar and the title; Usage shows credits per period", async () => {
  await withCloud({ variant: "classic", before: async (cloud) => {
    await createAgent(cloud, { name: NAME });
    cloud.setUsage(id(cloud), {
      container: { seconds: 600, billedMinutes: 10, credits: 25, segments: 2, openSegments: 0, pricePerMinuteCredits: 2.5 },
      tokens: { credits: 312.4, inputTokens: 1000, outputTokens: 100, requests: 388 },
    });
  } }, async ({ page, cloud }) => {
    await open(page);
    await cloudMenuItem(page, NAME, "Rename…");
    const rename = page.getByRole("dialog", { name: "Rename cloud session" });
    await expect(rename.getByLabel("Name")).toHaveValue(NAME);
    await rename.getByLabel("Name").fill("Morning   digest ");
    await rename.getByRole("button", { name: "Save" }).click();
    await expect(rename).toHaveCount(0);
    await expect(row(page, "Morning digest")).toBeVisible();
    await expect(row(page)).toHaveCount(0);
    await expect(page.getByRole("heading", { name: "Morning digest" }).first()).toBeVisible();
    expect(cloud.calls("PATCH", `/api/cloud-agents/${agentNamed(cloud, "Morning digest").agentId}`).map((call) => call.body)).toEqual([{ name: "Morning digest" }]);

    await cloudMenuItem(page, "Morning digest", "Usage…");
    const usage = page.getByRole("dialog", { name: "Usage of Morning digest" });
    const table = usage.getByTestId("cloud-usage");
    await expect(table).toContainText("Cloud machine");
    await expect(table).toContainText("10 minutes");
    await expect(table).toContainText("25 credits");
    await expect(table).toContainText("388 requests");
    await expect(table).toContainText("312.4 credits");
    await expect(table).toContainText("337.4 credits");
    await expect(table).not.toContainText("$");
    const path = `/api/cloud-agents/${agentNamed(cloud, "Morning digest").agentId}/usage`;
    await expect(usage.getByRole("radio", { name: "30 days" })).toHaveAttribute("aria-checked", "true");
    await usage.getByRole("radio", { name: "24 hours" }).click();
    await expect.poll(() => cloud.calls("GET", path).map((call) => call.query.window)).toEqual(["30d", "24h"]);
    await usage.getByRole("radio", { name: "7 days" }).click();
    await expect.poll(() => cloud.calls("GET", path).map((call) => call.query.window)).toEqual(["30d", "24h", "7d"]);
    await expect(table).toContainText("337.4 credits");
    // No model usage reads as not available, not as zero.
    await usage.getByRole("button", { name: "Done" }).click();
    await expect(usage).toHaveCount(0);
    cloud.setUsage(agentNamed(cloud, "Morning digest").agentId, { tokens: null });
    await cloudMenuItem(page, "Morning digest", "Usage…");
    await expect(page.getByRole("dialog", { name: "Usage of Morning digest" }).getByTestId("cloud-usage")).toContainText("Not available right now");
  });
});

test("classic menu: Delete asks first; Cancel keeps the session and Delete removes it", async () => {
  await withCloud({ variant: "classic", before: async (cloud) => { await createAgent(cloud, { name: "Keeper" }); await createAgent(cloud, { name: NAME }); } }, async ({ page, cloud }) => {
    await open(page);
    const agentId = id(cloud);
    await cloudMenuItem(page, NAME, "Delete…");
    let confirm = page.getByRole("alertdialog", { name: `Delete ${NAME}?` });
    await expect(confirm).toContainText("Its conversation and history are deleted in the cloud. This cannot be undone.");
    await confirm.getByRole("button", { name: "Cancel" }).click();
    await expect(confirm).toHaveCount(0);
    await expect(row(page)).toBeVisible();
    expect(cloud.calls("DELETE", `/api/cloud-agents/${agentId}`)).toEqual([]);

    // From the sidebar row's own menu this time.
    await page.getByTestId("cloud-sidebar").getByRole("button", { name: `Actions for ${NAME}`, exact: true }).click();
    await page.getByRole("menu", { name: `Actions for ${NAME}` }).getByRole("menuitem", { name: "Delete…" }).click();
    confirm = page.getByRole("alertdialog", { name: `Delete ${NAME}?` });
    await confirm.getByRole("button", { name: "Delete" }).click();
    await expect(row(page)).toHaveCount(0);
    await expect(chat(page)).toHaveCount(0);
    await expect(row(page, "Keeper")).toBeVisible();
    expect(cloud.calls("DELETE", `/api/cloud-agents/${agentId}`)).toHaveLength(1);
    expect(cloud.agents().map((agent) => agent.name)).toEqual(["Keeper"]);
  });
});
