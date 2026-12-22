import { expect, test, type Page } from "@playwright/test";
import { writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { auto, botId, setFocused, sidebar, snapshot, withAutoApp } from "./crew-auto-helpers.js";

test.setTimeout(240_000);

const region = (page: Page) => page.getByRole("region", { name: "Automations" });
async function newAutomation(page: Page) {
  await openWorkspaceEntry(page, "Automations");
  await region(page).getByRole("button", { name: "New", exact: true }).click();
  await page.getByRole("dialog", { name: "What should happen?" }).getByRole("button", { name: "Set it up yourself" }).click();
  return page.getByRole("dialog", { name: "New automation" });
}
/** The test clock starts at 06:00 UTC tomorrow, so a few hours later is still the same day. */
const morning = () => { const next = new Date(); next.setUTCDate(next.getUTCDate() + 1); next.setUTCHours(6, 0, 0, 0); return String(next.getTime() - Date.now()); };

test("Crew routines: a routine's own model answers its runs (GP-58)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const editor = await newAutomation(page);
    await editor.getByRole("button", { name: /^Who does it: / }).click();
    await page.getByRole("menu").last().getByRole("menuitemcheckbox", { name: "Nova", exact: true }).click();
    await editor.getByLabel("Name", { exact: true }).fill("Small model brief");
    await editor.getByLabel("What it does").fill("Brief me.");
    await editor.getByRole("button", { name: /^Model/ }).click();
    await page.getByRole("option", { name: /experiential-small|Experiential Small/i }).first().click();
    await editor.getByRole("button", { name: "Create" }).click();
    const panel = region(page).getByRole("complementary", { name: "Small model brief" });
    gateway.script([{ text: "Brief done." }]);
    await panel.getByRole("button", { name: "Run now" }).click();
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    expect(gateway.completions().at(-1)!.model).toBe("experiential-small");
  });
});

test("Crew routines: an interval kept to 9 to 12 on weekdays shows six blocks a weekday and none at the weekend (GP-58)", async () => {
  await withAutoApp(async ({ page }) => {
    const nova = await botId(page, "Nova");
    const start = new Date(); start.setUTCHours(9, 0, 0, 0);
    await auto(page, "save", null, { name: "Inbox sweep", instructions: "Sweep.", chat: { kind: "bot", id: nova }, timeZone: "UTC",
      schedule: { kind: "interval", everyMinutes: 30, startAt: start.getTime(), from: "09:00", to: "12:00", days: [1, 2, 3, 4, 5] } });
    await openWorkspaceEntry(page, "Automations");
    await region(page).getByRole("radio", { name: "Calendar" }).click();
    await region(page).getByRole("radio", { name: "Week" }).click().catch(() => {});
    await region(page).getByRole("button", { name: "Next week" }).click();
    await expect(region(page).getByRole("button", { name: /^Inbox sweep · / })).toHaveCount(30);
    const titles = await region(page).getByRole("button", { name: /^Inbox sweep · / }).evaluateAll((nodes) => nodes.map((node) => node.getAttribute("title")));
    expect(new Set(titles.map((title) => title!.replace(/^Inbox sweep · /, ""))).size).toBe(6);
  }, { EXP_CODE_DESKTOP_DISCOVERY: "all" });
});

test("Crew routines: a routine in a channel posts there and its bots answer (GP-58)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const roster = await page.evaluate(() => window.desktop.crew.roster());
    const team = roster.channels.find((channel) => channel.name === "Launch team")!;
    await auto(page, "save", null, { name: "Team standup", instructions: "Post the standup.", chat: { kind: "channel", id: team.id }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" });
    await openWorkspaceEntry(page, "Automations");
    await region(page).getByRole("button", { name: /^Team standup, / }).click();
    gateway.script([{ text: "Standup: all green." }]);
    await region(page).getByRole("complementary", { name: "Team standup" }).getByRole("button", { name: "Run now" }).click();
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    await page.keyboard.press("Escape"); await page.keyboard.press("Escape");
    await sidebar(page).getByRole("button", { name: /^Launch team\b/ }).first().click();
    await expect(page.getByText("Standup: all green.")).toBeVisible({ timeout: 30_000 });
  });
});

test("Crew routines: \"When a new message arrives\" is set up in words, and a changed inbox starts one run (GP-58)", async () => {
  await withAutoApp(async ({ page, gateway, root }) => {
    const nova = await botId(page, "Nova");
    const feedFile = join(root, "feed.txt");
    await writeFile(feedFile, "first");
    await page.evaluate(([command, file]) => window.desktop.addCustomServer({ name: "Fixture", transport: "stdio", command: "node", args: [command!], env: { FIXTURE_FEED_FILE: file! } }, { enabled: true }),
      [resolve("tests/fixtures/stdio-mcp-server.mjs"), feedFile]);
    const fixture = () => page.evaluate(async () => (await window.desktop.connectors()).find((row) => row.name === "Fixture" && row.connectionId));
    await expect.poll(fixture, { timeout: 60_000 }).toBeTruthy();
    await page.evaluate(([bot, id]) => window.desktop.crew.setConnectors(bot!, [id!]), [nova, (await fixture())!.id]);
    const editor = await newAutomation(page);
    await editor.getByRole("radio", { name: "App event" }).click();
    await editor.getByRole("button", { name: /^Who does it: / }).click();
    await page.getByRole("menu").last().getByRole("menuitemcheckbox", { name: "Nova", exact: true }).click();
    await expect(editor.getByRole("button", { name: "What to check: When a new message arrives" })).toBeVisible({ timeout: 30_000 });
    await expect(editor.getByLabel("Arguments")).toHaveCount(0);
    await editor.getByLabel("Name", { exact: true }).fill("New mail");
    await editor.getByLabel("What it does").fill("Tell me what arrived.");
    await editor.getByRole("button", { name: "Create" }).click();
    await expect.poll(async () => (await snapshot(page)).automations.find((entry) => entry.name === "New mail")?.app?.args).toEqual({});
    await auto(page, "testAdvanceClock", 16 * 60_000);
    await expect.poll(async () => !!(await snapshot(page)).automations.find((entry) => entry.name === "New mail")?.app?.lastDigest, { timeout: 30_000 }).toBe(true);
    gateway.script([{ text: "A new message came in." }]);
    await writeFile(feedFile, "second");
    await auto(page, "testAdvanceClock", 16 * 60_000);
    await expect.poll(async () => (await snapshot(page)).runs.filter((run) => run.name === "New mail" && run.status === "done").length, { timeout: 30_000 }).toBe(1);
    await auto(page, "testAdvanceClock", 16 * 60_000);
    await page.waitForTimeout(1500);
    expect((await snapshot(page)).runs.filter((run) => run.name === "New mail")).toHaveLength(1);
  });
});

test("Crew routines: \"When I arrive\" runs on the first return after its hours away, once a day (GP-58)", async () => {
  await withAutoApp(async ({ app, page, gateway }) => {
    const editor = await newAutomation(page);
    await editor.getByRole("radio", { name: "When I arrive" }).click();
    await editor.getByLabel("Name", { exact: true }).fill("Welcome back");
    await editor.getByLabel("Hours away first").fill("2");
    await editor.getByLabel("What it does").fill("Say what happened while I was away.");
    await editor.getByRole("button", { name: "Create" }).click();
    await expect(region(page).getByRole("complementary", { name: "Welcome back" })).toContainText("When you come back after 2 hours away");
    const runs = async () => (await snapshot(page)).runs.filter((run) => run.name === "Welcome back").length;
    gateway.script([{ text: "Here is what happened." }]);
    await setFocused(app, false);
    await auto(page, "testAdvanceClock", 3 * 3_600_000);
    await setFocused(app, true);
    await expect.poll(runs, { timeout: 30_000 }).toBe(1);
    await setFocused(app, false);
    await auto(page, "testAdvanceClock", 3 * 3_600_000);
    await setFocused(app, true);
    await page.waitForTimeout(1500);
    expect(await runs()).toBe(1);
    expect((await snapshot(page)).runs.find((run) => run.name === "Welcome back")!.cause).toBe("arrival");
  }, { EXP_CODE_CREW_TEST_CLOCK_OFFSET_MS: morning() });
});

test("Crew routines: Home's Today lists what the automations still do today, for a new profile too (GP-58)", async () => {
  await withAutoApp(async ({ page }) => {
    const nova = await botId(page, "Nova");
    await auto(page, "save", null, { name: "Evening wrap", instructions: "Wrap up.", chat: { kind: "bot", id: nova }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" });
    await sidebar(page).getByRole("button", { name: "Home", exact: true }).click();
    const today = page.getByRole("region", { name: "Today" });
    await expect(today).toContainText("Evening wrap · Nova");
    await expect(today).toContainText("11:00 PM");
    await today.getByRole("button", { name: /Evening wrap/ }).click();
    await expect(region(page).getByRole("complementary", { name: "Evening wrap" })).toBeVisible();
  }, { EXP_CODE_CREW_TEST_CLOCK_OFFSET_MS: morning(), EXP_CODE_DESKTOP_DISCOVERY: "on" });
});

test("Crew routines: a goal routine in a channel is worked by its lead until the lead calls goal_done (GP-58)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const roster = await page.evaluate(() => window.desktop.crew.roster());
    const team = roster.channels.find((channel) => channel.name === "Launch team")!;
    await auto(page, "save", null, { name: "Ship the notes", instructions: "Get the launch notes written.", chat: { kind: "channel", id: team.id },
      schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC", goal: { maxTurns: 3, maxCredits: 100, maxMinutes: 60 } });
    await openWorkspaceEntry(page, "Automations");
    await region(page).getByRole("button", { name: /^Ship the notes, / }).click();
    gateway.script([{ calls: [{ name: "goal_done", arguments: { summary: "Notes written." } }] }, { text: "The notes are written." }]);
    await region(page).getByRole("complementary", { name: "Ship the notes" }).getByRole("button", { name: "Run now" }).click();
    await expect.poll(async () => (await snapshot(page)).goals.at(-1)?.status, { timeout: 60_000 }).toBe("done");
    const goal = (await snapshot(page)).goals.at(-1)!;
    expect(goal.chat).toEqual({ kind: "channel", id: team.id });
    expect(goal.progress).toBe("Notes written.");
    // The turn went to the channel's lead.
    const lead = roster.bots.find((bot) => bot.id === team.leadId)!;
    expect(JSON.stringify(gateway.completions().find((body) => JSON.stringify(body).includes("Get the launch notes written.")) ?? null)).toContain(lead.name);
  });
});
