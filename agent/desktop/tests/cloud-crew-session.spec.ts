/** A cloud bot's session in Crew: the turn view, steering and stopping, and its menu (schedules, Keep on, Usage, Rename, Delete). */
import { expect, test, type Locator, type Page } from "@playwright/test";
import {
  agentNamed, chat, chooseRepeat, cloudMenuItem, composerBox, expectRichTurn, lastRunId, panel, RICH_SCRIPT, sendCloud, stopButton, withCloud,
} from "./cloud-helpers.js";
import { newFromMenu, starterCrew } from "./crew-helpers.js";
import type { FakeCloudAgents } from "../../src/testing/fake-cloud-agents.js";

const NAME = "Night owl";
const crewNav = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const botRow = (page: Page, name = NAME): Locator => crewNav(page).getByRole("button", { name: new RegExp(`^${name}`) }).first();
const id = (cloud: FakeCloudAgents, name = NAME) => agentNamed(cloud, name).agentId;
const patches = (cloud: FakeCloudAgents, name = NAME) => cloud.calls("PATCH", `/api/cloud-agents/${id(cloud, name)}`).map((call) => call.body);
const roster = (page: Page) => page.evaluate(() => window.desktop.crew.roster());

/** The starter crew plus the cloud bot "Night owl", its chat open. */
async function cloudBot(page: Page): Promise<void> {
  await starterCrew(page);
  await newFromMenu(page, "New cloud bot…");
  const dialog = page.getByRole("dialog", { name: "New cloud bot" });
  await dialog.getByLabel("Name").fill(NAME);
  await dialog.getByRole("button", { name: "Create" }).click();
  await expect(chat(page).getByTestId("cloud-empty")).toContainText(NAME);
}

test("Crew cloud chat: the turn view, then Enter steers a working turn and Stop stops one", async () => {
  await withCloud({ variant: "crew" }, async ({ page, cloud }) => {
    await cloudBot(page);
    cloud.scriptNextRun(id(cloud), RICH_SCRIPT);
    await sendCloud(page, "Prepare the morning summary");
    await expectRichTurn(page);

    cloud.scriptNextRun(id(cloud), [
      { type: "text", delta: "Reading the queue. " }, { hold: true },
      { type: "text", delta: "Flagged two urgent items." }, { type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 0 },
    ]);
    await sendCloud(page, "Check the queue");
    await expect(chat(page).getByText("Reading the queue.")).toBeVisible({ timeout: 15_000 });
    // The roster row says it is working.
    await expect(botRow(page).locator('[role=img][aria-label="Cloud session, Working"]')).toHaveCount(1);
    await expect(composerBox(page)).toHaveAttribute("placeholder", `${NAME} is working. Enter sends into the turn`);
    await sendCloud(page, "Only the urgent ones");
    const steered = chat(page).getByTestId("steered-message");
    await expect(steered).toContainText("Only the urgent ones");
    await expect(steered).toContainText("Sent mid-turn");
    const steerRun = lastRunId(cloud, id(cloud));
    expect(cloud.calls("POST", `/api/cloud-agents/${id(cloud)}/runs/${steerRun}/steer`).map((call) => call.body)).toEqual([{ text: "Only the urgent ones" }]);
    cloud.release(id(cloud));
    await expect(chat(page).getByText("Flagged two urgent items.")).toBeVisible({ timeout: 15_000 });
    await expect(stopButton(page)).toHaveCount(0);

    cloud.scriptNextRun(id(cloud), [{ type: "text", delta: "Starting the long sweep. " }, { hold: true }]);
    await sendCloud(page, "Sweep everything");
    await expect(chat(page).getByText("Starting the long sweep.")).toBeVisible({ timeout: 15_000 });
    await stopButton(page).click();
    const stopped = lastRunId(cloud, id(cloud));
    await expect.poll(() => cloud.calls("POST", `/api/cloud-agents/${id(cloud)}/runs/${stopped}/stop`).length).toBe(1);
    await expect(stopButton(page)).toHaveCount(0, { timeout: 15_000 });
    await expect(chat(page).getByText("You stopped this.")).toBeVisible();
    await expect(chat(page).getByTestId("turn")).toHaveCount(3);
  });
});

test("Crew cloud menu: interval and cron schedules with the next run, a skipped slot, and Keep on", async () => {
  await withCloud({ variant: "crew" }, async ({ page, cloud }) => {
    await cloudBot(page);
    await cloudMenuItem(page, NAME, "Schedule…", panel(page));
    let dialog = page.getByRole("dialog", { name: `Schedule for ${NAME}` });
    await dialog.getByLabel("Each run asks").fill("Triage the overnight queue");
    await chooseRepeat(page, dialog, "Every few minutes");
    await dialog.getByLabel("Every (minutes)").fill("120");
    await dialog.getByRole("button", { name: "Save" }).click();
    await expect(panel(page).getByTestId("cloud-panel-next")).toHaveText(/^Next run /);
    await expect(panel(page).getByRole("heading", { name: "Schedule", exact: true })).toHaveAttribute("title", "Every 2 hours");
    expect(patches(cloud).at(-1)).toEqual({ schedule: { intervalSeconds: 7200, prompt: "Triage the overnight queue", enabled: true } });

    await cloudMenuItem(page, NAME, "Edit schedule…", panel(page));
    dialog = page.getByRole("dialog", { name: `Schedule for ${NAME}` });
    await chooseRepeat(page, dialog, "Custom (cron)");
    await dialog.getByLabel("Cron (minute hour day month weekday)").fill("0 */4 * * *");
    await dialog.getByRole("button", { name: "Save" }).click();
    await expect(dialog).toHaveCount(0);
    await expect(panel(page).getByTestId("cloud-panel-next")).toHaveText(/^Next run /);
    await expect(panel(page).getByRole("heading", { name: "Schedule", exact: true })).toHaveAttribute("title", /^0 \*\/4 \* \* \* \(/);
    expect((patches(cloud).at(-1) as { schedule: Record<string, unknown> }).schedule).toMatchObject({ cron: "0 */4 * * *", prompt: "Triage the overnight queue", enabled: true });

    // A slot due while the previous turn still works is skipped, in words.
    cloud.scriptNextRun(id(cloud), [{ type: "text", delta: "Still on it. " }, { hold: true }]);
    await sendCloud(page, "long one");
    await expect(chat(page).getByText("Still on it.")).toBeVisible({ timeout: 15_000 });
    expect(cloud.fireSchedule(id(cloud))).toBeNull();
    cloud.release(id(cloud));
    await expect(stopButton(page)).toHaveCount(0, { timeout: 15_000 });
    // The panel says it right away; the dialog too.
    await expect(panel(page).locator('[data-cloud-outcome="skipped_busy"]')).toHaveText(/^Skipped .+: still working on the previous turn$/, { timeout: 15_000 });
    await cloudMenuItem(page, NAME, "Edit schedule…", panel(page));
    dialog = page.getByRole("dialog", { name: `Schedule for ${NAME}` });
    await expect(dialog.locator('[data-cloud-outcome="skipped_busy"]')).toHaveText(/^Skipped .+: still working on the previous turn$/);
    await dialog.getByRole("button", { name: "Cancel" }).click();

    await cloudMenuItem(page, NAME, /^Keep on/, panel(page));
    await expect(botRow(page).locator('[role=img][aria-label="Cloud session, Kept on"]')).toHaveCount(1);
    await expect(page.getByTestId("cloud-header")).toContainText("Kept on");
    await cloudMenuItem(page, NAME, /^Keep on/, panel(page));
    await expect(botRow(page).locator('[role=img][aria-label="Cloud session, Kept on"]')).toHaveCount(0);
    expect(patches(cloud).slice(-2)).toEqual([{ keepOn: true }, { keepOn: false }]);
  });
});

test("Crew cloud menu: Usage per period, and Rename renames the agent and the roster bot", async () => {
  await withCloud({ variant: "crew" }, async ({ page, cloud }) => {
    await cloudBot(page);
    cloud.setUsage(id(cloud), { container: { seconds: 300, billedMinutes: 5, credits: 12.5, segments: 1, openSegments: 0, pricePerMinuteCredits: 2.5 } });
    await cloudMenuItem(page, NAME, "Usage…", panel(page));
    const usage = page.getByRole("dialog", { name: `Usage of ${NAME}` });
    await expect(usage.getByTestId("cloud-usage")).toContainText("5 minutes");
    await expect(usage.getByTestId("cloud-usage")).toContainText("12.5 credits");
    await expect(usage.getByTestId("cloud-usage")).toContainText("388 requests");
    await usage.getByRole("radio", { name: "7 days" }).click();
    // The panel reads the last 30 days on its own; the dialog starts at 30 days too, then 7.
    await expect.poll(() => cloud.calls("GET", `/api/cloud-agents/${id(cloud)}/usage`).map((call) => call.query.window).at(-1)).toBe("7d");
    await usage.getByRole("button", { name: "Done" }).click();

    await cloudMenuItem(page, NAME, "Rename…", panel(page));
    const rename = page.getByRole("dialog", { name: "Rename cloud session" });
    await rename.getByLabel("Name").fill("Early bird");
    await rename.getByRole("button", { name: "Save" }).click();
    await expect(rename).toHaveCount(0);
    await expect(botRow(page, "Early bird")).toBeVisible();
    await expect(crewNav(page).getByRole("button", { name: new RegExp(`^${NAME}`) })).toHaveCount(0);
    await expect.poll(async () => (await roster(page)).bots.map((bot) => bot.name)).toContain("Early bird");
    expect(cloud.agents().map((agent) => agent.name)).toEqual(["Early bird"]);
  });
});

test("Crew cloud menu: Delete removes the bot from the roster, and the agent is deleted when the undo window ends", async () => {
  await withCloud({ variant: "crew" }, async ({ page, cloud }) => {
    await cloudBot(page);
    const agentId = id(cloud);
    await cloudMenuItem(page, NAME, "Delete…", panel(page));
    let confirm = page.getByRole("alertdialog", { name: `Delete ${NAME}?` });
    await confirm.getByRole("button", { name: "Cancel" }).click();
    await expect(botRow(page)).toBeVisible();

    await cloudMenuItem(page, NAME, "Delete…", panel(page));
    confirm = page.getByRole("alertdialog", { name: `Delete ${NAME}?` });
    await confirm.getByRole("button", { name: "Delete" }).click();
    await expect(crewNav(page).getByRole("button", { name: new RegExp(`^${NAME}`) })).toHaveCount(0);
    expect((await roster(page)).bots.map((bot) => bot.name)).not.toContain(NAME);
    // The removal can still be undone: the agent is not deleted yet.
    expect(cloud.calls("DELETE", `/api/cloud-agents/${agentId}`)).toEqual([]);
    // The roster's undo window (CREW_UNDO_MS, 6 s) ends, the bot is purged, and its agent goes with it.
    await expect.poll(() => cloud.calls("DELETE", `/api/cloud-agents/${agentId}`).length, { timeout: 15_000 }).toBe(1);
    expect(cloud.agents()).toEqual([]);
  });
});
