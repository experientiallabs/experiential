/** Cloud sessions in the classic app: who sees them, the sidebar list with machine states, and making one. */
import { expect, test } from "@playwright/test";
import { agentNamed, capabilitiesRead, chat, chooseRepeat, chooseTime, chooseZone, cloudMenu, cloudMenuItem, composerBox, createAgent, sendCloud, withCloud } from "./cloud-helpers.js";

const sidebar = (page: import("@playwright/test").Page) => page.getByTestId("cloud-sidebar");
const createDialog = (page: import("@playwright/test").Page) => page.getByRole("dialog", { name: "New cloud session" });

for (const [label, cloud] of [["turned off for the account", { enabled: false }], ["an older server without capabilities (404)", { capabilitiesStatus: 404 as const }]] as const) {
  test(`classic: cloud sessions are hidden when ${label}`, async () => {
    await withCloud({ variant: "classic", firstRun: true, cloud }, async ({ page, cloud: fake }) => {
      const start = page.getByRole("dialog", { name: "How do you want to start?" });
      await expect(start).toBeVisible();
      await capabilitiesRead(fake);
      await expect(start.getByRole("button", { name: /Start fresh/ })).toBeVisible();
      await expect(start.locator('[data-choice="cloud"]')).toHaveCount(0);
      await expect(start.getByRole("button", { name: /Make a cloud agent/ })).toHaveCount(0);
      await start.getByRole("button", { name: /Start fresh/ }).click();
      await expect(page.getByRole("textbox", { name: /Message/ }).first()).toBeVisible();
      await expect(sidebar(page)).toHaveCount(0);
      await expect(page.getByRole("button", { name: "New cloud session" })).toHaveCount(0);
      // Nothing beyond capabilities was asked of the cloud.
      expect(fake.requests.filter((request) => request.path !== "/api/cloud-agents/capabilities").map((request) => `${request.method} ${request.path}`)).toEqual([]);
    });
  });
}

test("classic: the Cloud group lists every session with its mark and the platform's state word", async () => {
  // One row per rung of the platform's precedence, plus a machine that is not reporting (not a state of its own).
  const states: [string, string, Record<string, unknown>][] = [
    ["Sleeper", "Sleeping", {}],
    ["Keeper", "Kept on", { container: "running", process: "idle", keepOn: true }],
    ["Napper", "Sleeping", { container: "stopped", keepOn: true }],
    ["Runner", "Running", { container: "running", process: "idle" }],
    ["Busy", "Working", { container: "running", process: "busy" }],
    ["Waker", "Waking up", { container: "starting", process: "starting" }],
    ["Resting", "Turned off", { desired: "stopped", container: "running" }],
    ["Broke", "Out of credits", { outOfCredits: true, container: "running", keepOn: true }],
    ["Unpaid", "Out of credits", { stoppedForCredits: true, desired: "stopped" }],
    ["Faraway", "Sleeping", { hostOnline: false }],
  ];
  await withCloud({ variant: "classic", before: async (cloud) => {
    for (const [name, , state] of states) {
      await createAgent(cloud, { name });
      if (Object.keys(state).length) cloud.setAgentState(agentNamed(cloud, name).agentId, state);
    }
  } }, async ({ page }) => {
    await expect(sidebar(page)).toBeVisible({ timeout: 15_000 });
    await expect(sidebar(page).getByRole("heading", { name: "Cloud" })).toBeVisible();
    const list = sidebar(page).getByRole("list", { name: "Cloud" });
    await expect(list.getByRole("listitem")).toHaveCount(states.length);
    for (const [name, state] of states) {
      const row = list.getByRole("button", { name: `${name}, cloud session, ${state}`, exact: true });
      await expect(row).toBeVisible();
      await expect(row.locator(`[role=img][aria-label="Cloud session, ${state}"]`)).toHaveCount(1);
      await expect(row).toContainText(state);
    }
    await expect(sidebar(page)).not.toContainText("Not reachable");
    // Opening one shows its chat with the same state word in its bar.
    await list.getByRole("button", { name: /^Resting, cloud session/ }).click();
    await expect(chat(page).locator(".cloud-bar")).toContainText("Turned off");
    await expect(composerBox(page)).toHaveAttribute("placeholder", "Turned off. Turn it on to send a message");
    // The group folds.
    await sidebar(page).getByRole("button", { name: "Cloud", exact: true }).click();
    await expect(list).toBeHidden();
    await sidebar(page).getByRole("button", { name: "Cloud", exact: true }).click();
    await expect(list).toBeVisible();
  });
});

test("classic: New cloud session on demand presets the recommended model and lands in its empty chat", async () => {
  await withCloud({ variant: "classic" }, async ({ page, cloud }) => {
    await expect(sidebar(page)).toBeVisible({ timeout: 15_000 });
    await page.getByRole("button", { name: "New cloud session" }).click();
    const dialog = createDialog(page);
    await expect(dialog.getByRole("button", { name: "Model: Claude Fable 5.1" })).toBeVisible();
    await expect(dialog.getByRole("radio", { name: "On demand" })).toHaveAttribute("aria-checked", "true");
    // Container time is free here: the line says only when it sleeps.
    await expect(dialog.getByTestId("cloud-runs-line")).toHaveAttribute("title", "Sleeps after 5 minutes idle");
    await expect(dialog.getByTestId("cloud-runs-line")).not.toContainText("Sleeps");
    // Only models that may run as an agent are offered.
    await dialog.getByRole("button", { name: "Model: Claude Fable 5.1" }).click();
    const models = page.getByRole("menu", { name: "Model" });
    await expect(models.getByRole("menuitemcheckbox")).toHaveText(["Claude Fable 5.1", "GPT-5.5"]);
    await page.keyboard.press("Escape");
    await expect(models).toHaveCount(0);
    // A name is needed.
    await dialog.getByRole("button", { name: "Create" }).click();
    await expect(dialog.getByRole("alert")).toHaveText("Give it a name.");
    await dialog.getByLabel("Name").fill("Daily digest");
    await dialog.getByLabel("What it should do").fill("Summarize new issues.");
    await dialog.getByRole("button", { name: "Create" }).click();
    await expect(dialog).toHaveCount(0);
    await expect(chat(page).getByTestId("cloud-empty")).toContainText("Daily digest");
    // The empty chat shows only the name.
    await expect(chat(page).getByTestId("cloud-empty")).toHaveText("Daily digest");
    await expect(sidebar(page).getByRole("button", { name: "Daily digest, cloud session, Sleeping" })).toHaveAttribute("aria-current", "page");
    expect(cloud.calls("POST", "/api/cloud-agents").map((call) => call.body)).toEqual([{ name: "Daily digest", model: "claude-fable-5.1", instructions: "Summarize new issues." }]);
    // The chat works from there.
    await sendCloud(page, "first run");
    await expect(chat(page).getByText("Done: first run")).toBeVisible({ timeout: 15_000 });
  });
});

test("classic: Always on and On a schedule send keepOn, an interval and a weekdays cron in a time zone", async () => {
  await withCloud({ variant: "classic" }, async ({ page, cloud }) => {
    await expect(sidebar(page)).toBeVisible({ timeout: 15_000 });
    const create = async (name: string, fill: (dialog: import("@playwright/test").Locator) => Promise<void>) => {
      await page.getByRole("button", { name: "New cloud session" }).click();
      const dialog = createDialog(page);
      await dialog.getByLabel("Name").fill(name);
      await fill(dialog);
      await dialog.getByRole("button", { name: "Create" }).click();
      await expect(dialog).toHaveCount(0);
      await expect(chat(page).getByTestId("cloud-empty")).toContainText(name);
      return cloud.calls("POST", "/api/cloud-agents").at(-1)!.body as Record<string, unknown>;
    };

    const always = await create("Watcher", async (dialog) => { await dialog.getByRole("radio", { name: "Always on" }).click(); });
    expect(always).toEqual({ name: "Watcher", model: "claude-fable-5.1", keepOn: true });
    // Kept on once its machine runs (it starts on the first message).
    await expect(sidebar(page).getByRole("button", { name: "Watcher, cloud session, Sleeping" })).toBeVisible();
    await sendCloud(page, "start watching");
    await expect(chat(page).getByText("Done: start watching")).toBeVisible({ timeout: 15_000 });
    await expect(sidebar(page).getByRole("button", { name: "Watcher, cloud session, Kept on" })).toBeVisible();

    const interval = await create("Pinger", async (dialog) => {
      await dialog.getByRole("radio", { name: "On a schedule" }).click();
      // A scheduled session needs to know what to do on each run.
      await dialog.getByRole("button", { name: "Create" }).click();
      await expect(dialog.getByRole("alert")).toHaveText("Say what it should do on each scheduled run.");
      await dialog.getByLabel("What it should do").fill("Check the status page");
      await chooseRepeat(page, dialog, "Every few minutes");
      await dialog.getByLabel("Every (minutes)").fill("15");
    });
    expect(interval).toEqual({ name: "Pinger", model: "claude-fable-5.1", instructions: "Check the status page",
      schedule: { intervalSeconds: 900, prompt: "Check the status page", enabled: true } });
    await expect(chat(page).getByTestId("cloud-next-run")).toHaveText(/^Next run /);
    await expect(chat(page).getByTestId("cloud-next-run")).toHaveAttribute("title", "Every 15 minutes");

    const weekdays = await create("Standup", async (dialog) => {
      await dialog.getByLabel("What it should do").fill("Write the standup");
      await dialog.getByRole("radio", { name: "On a schedule" }).click();
      await expect(dialog.getByRole("button", { name: "Repeat: Every weekday" })).toBeVisible();
      await chooseTime(page, dialog, "7:30");
      await chooseZone(page, dialog, "Asia/Tokyo");
    });
    expect(weekdays).toEqual({ name: "Standup", model: "claude-fable-5.1", instructions: "Write the standup",
      schedule: { cron: "30 7 * * 1-5", timezone: "Asia/Tokyo", prompt: "Write the standup", enabled: true } });
    await expect(chat(page).getByTestId("cloud-next-run")).toHaveText(/^Next run /);
    await expect(chat(page).getByTestId("cloud-next-run")).toHaveAttribute("title", "Weekdays at 07:30 (Asia/Tokyo)");
  });
});

test("classic: Make a cloud agent on the first-run start screen opens New cloud session and lands in its chat", async () => {
  await withCloud({ variant: "classic", firstRun: true }, async ({ page, cloud }) => {
    const start = page.getByRole("dialog", { name: "How do you want to start?" });
    await expect(start).toBeVisible();
    await start.getByRole("button", { name: /Make a cloud agent/ }).click();
    await expect(start).toHaveCount(0);
    const dialog = createDialog(page);
    await expect(dialog).toBeVisible();
    await dialog.getByLabel("Name").fill("Night shift");
    await dialog.getByRole("button", { name: "Create" }).click();
    await expect(chat(page).getByTestId("cloud-empty")).toContainText("Night shift");
    expect(cloud.agents().map((agent) => agent.name)).toEqual(["Night shift"]);
    await sendCloud(page, "hello");
    await expect(chat(page).getByText("Done: hello")).toBeVisible({ timeout: 15_000 });
  });
});

test("classic: a key with no member hides New cloud session and says so in the Cloud group with Sign in again", async () => {
  await withCloud({ variant: "classic", firstRun: true, cloud: { createBlockedReason: "key_has_no_owner" } }, async ({ page, cloud }) => {
    const start = page.getByRole("dialog", { name: "How do you want to start?" });
    await expect(start).toBeVisible();
    await capabilitiesRead(cloud);
    await expect(start.getByRole("button", { name: /Start fresh/ })).toBeVisible();
    await expect(start.locator('[data-choice="cloud"]')).toHaveCount(0);
    await start.getByRole("button", { name: /Start fresh/ }).click();
    await expect(sidebar(page)).toBeVisible({ timeout: 15_000 });
    const line = sidebar(page).getByRole("alert");
    await expect(line).toContainText("This sign-in key belongs to no member. Sign in again to make your own.");
    // Not clicked: it starts a real sign-in.
    await expect(line.getByRole("button", { name: "Sign in again" })).toBeVisible();
    await expect(page.getByRole("button", { name: "New cloud session" })).toHaveCount(0);
    expect(cloud.calls("POST", "/api/cloud-agents")).toEqual([]);
  });
});

test("classic: no room for a new machine hides New cloud session while the sessions still list and open", async () => {
  await withCloud({ variant: "classic", firstRun: true, before: async (cloud) => {
    await createAgent(cloud, { name: "Existing" });
    cloud.setCapabilities({ createBlockedReason: "no_host_capacity" });
  } }, async ({ page, cloud }) => {
    const start = page.getByRole("dialog", { name: "How do you want to start?" });
    await expect(start).toBeVisible();
    await capabilitiesRead(cloud);
    await expect(start.locator('[data-choice="cloud"]')).toHaveCount(0);
    await start.getByRole("button", { name: /Start fresh/ }).click();
    await expect(sidebar(page).getByRole("button", { name: "Existing, cloud session, Sleeping" })).toBeVisible({ timeout: 15_000 });
    await expect(page.getByRole("button", { name: "New cloud session" })).toHaveCount(0);
    const line = sidebar(page).getByRole("alert");
    await expect(line).toContainText("No cloud machine has room right now. Try again in a few minutes.");
    await expect(line.getByRole("button", { name: "Try again" })).toBeVisible();
    // Room again: Try again reads the capabilities and New cloud session comes back.
    cloud.setCapabilities({ createBlockedReason: null });
    await line.getByRole("button", { name: "Try again" }).click();
    await expect(page.getByRole("button", { name: "New cloud session" })).toBeVisible();
    await expect(sidebar(page).getByRole("alert")).toHaveCount(0);
    // The existing session still opens and works.
    await sidebar(page).getByRole("button", { name: /^Existing, cloud session/ }).click();
    await sendCloud(page, "still here");
    await expect(chat(page).getByText("Done: still here")).toBeVisible({ timeout: 15_000 });
  });
});

test("classic: a price per minute shows in the create dialog, the Keep on hint and the schedule dialog", async () => {
  await withCloud({ variant: "classic", before: async (cloud) => {
    await createAgent(cloud, { name: "Priced" });
    cloud.setCapabilities({ pricePerMinuteCredits: 2.5, idleStopSeconds: 600 });
  } }, async ({ page }) => {
    await expect(sidebar(page)).toBeVisible({ timeout: 15_000 });
    await page.getByRole("button", { name: "New cloud session" }).click();
    const dialog = createDialog(page);
    const runs = dialog.getByTestId("cloud-runs-line");
    // In the tooltip of Runs, not a line of its own.
    await expect(runs).toHaveAttribute("title", "Sleeps after 10 minutes idle · About 2.5 credits a minute while running");
    await expect(runs).not.toContainText("credits");
    await dialog.getByRole("radio", { name: "Always on" }).click();
    await expect(runs).toHaveAttribute("title", "Never sleeps · About 2.5 credits a minute while running");
    await dialog.getByRole("radio", { name: "On a schedule" }).click();
    await expect(runs).toHaveAttribute("title", "Sleeps after 10 minutes idle · About 2.5 credits a minute while running");
    await dialog.getByRole("button", { name: "Cancel" }).click();
    await expect(dialog).toHaveCount(0);

    await sidebar(page).getByRole("button", { name: /^Priced, cloud session/ }).click();
    const menu = await cloudMenu(page, "Priced");
    await expect(menu.getByRole("menuitemcheckbox", { name: /^Keep on/ })).toContainText("About 2.5 credits a minute while running");
    await page.keyboard.press("Escape");
    await cloudMenuItem(page, "Priced", "Schedule…");
    const cost = page.getByRole("dialog", { name: "Schedule for Priced" }).getByTestId("cloud-schedule-cost");
    await expect(cost).toHaveAttribute("title", "Sleeps after 10 minutes idle · About 2.5 credits a minute while running");
    await expect(cost).toHaveText("Schedule on");
  });
});
