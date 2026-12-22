import { expect, test, type Page } from "@playwright/test";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { auto, botId, sidebar, snapshot, withAutoApp } from "./crew-auto-helpers.js";

test.setTimeout(240_000);

const region = (page: Page) => page.getByRole("region", { name: "Automations" });
async function say(page: Page, text: string): Promise<void> {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}

test("Crew automation runs: the run header shows its report, Review while it waits on you, Run logs, and the page marks runs not seen yet (GP-20)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const nova = await botId(page, "Nova");
    await auto(page, "save", null, { name: "Notes job", instructions: "Write the notes.", chat: { kind: "bot", id: nova }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" });
    await openWorkspaceEntry(page, "Automations");
    await region(page).getByRole("button", { name: /^Notes job, / }).click();
    const panel = region(page).getByRole("complementary", { name: "Notes job" });
    gateway.script([{ calls: [{ name: "write", arguments: { path: "notes.md", content: "# Notes" } }] }, { text: "Notes written." }]);
    await panel.getByRole("button", { name: "Run now" }).click();
    await expect.poll(async () => (await page.evaluate(() => window.desktop.toolReviews())).length, { timeout: 30_000 }).toBe(1);
    await panel.getByRole("button", { name: /^today / }).first().click();
    const header = page.getByRole("region", { name: "Automation run" });
    await header.getByRole("button", { name: "Review" }).click();
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("Notes written.")).toBeVisible({ timeout: 30_000 });
    await header.getByRole("button", { name: "Show report" }).click();
    await expect(header.getByRole("definition").first()).toBeVisible();
    await expect(header).toContainText("Notes written.");
    await header.getByRole("button", { name: "Run logs" }).click();
    await expect(region(page).getByText("Runs of \"Notes job\"")).toBeVisible();

    // A second run finishes while its chat is closed: the page marks it until it is read.
    await page.keyboard.press("Escape");
    await sidebar(page).getByRole("button", { name: "Wren", exact: true }).click();
    gateway.script([{ text: "Second notes." }]);
    await auto(page, "runNow", (await snapshot(page)).automations[0]!.id);
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    await openWorkspaceEntry(page, "Automations");
    await region(page).getByRole("button", { name: /^Notes job, / }).click();
    await expect(panel.getByRole("img", { name: "Not seen yet" })).toHaveCount(1);
  });
});

test("Crew automation runs: waits for a file to change and for a thread to finish give one follow-up each (GP-20)", async () => {
  await withAutoApp(async ({ page, gateway, root }) => {
    const roster = await page.evaluate(() => window.desktop.crew.roster());
    const orin = roster.bots.find((bot) => bot.name === "Orin")!;
    const file = join(root, "report.txt");
    await writeFile(file, "draft");
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script([{ calls: [{ name: "wait_until", arguments: { label: "Report edited", kind: "file-changed", path: file } }] },
      { calls: [{ name: "wait_until", arguments: { label: "Orin idle", kind: "thread-idle", thread: orin.conversationId } }] }, { text: "Watching both." },
      // Orin's thread is already free: its follow-up comes as soon as Nova's turn ends.
      { text: "Orin's thread is free." }]);
    await say(page, "tell me when the report changes and when Orin is free");
    await expect(page.getByText("Watching both.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByText(/Waiting until .*report.txt changes/)).toHaveCount(0);
    await auto(page, "testAdvanceClock", 60_000);
    await expect(page.getByText("Orin's thread is free.")).toBeVisible({ timeout: 30_000 });
    expect((await snapshot(page)).waits.map((wait) => wait.label)).toEqual(["Report edited"]);
    gateway.script([{ text: "The report changed." }]);
    await new Promise((resolve) => setTimeout(resolve, 50));
    await writeFile(file, "final");
    await auto(page, "testAdvanceClock", 60_000);
    await expect(page.getByText("The report changed.")).toBeVisible({ timeout: 30_000 });
    expect((await snapshot(page)).waits).toEqual([]);
  });
});

test("Crew automation runs: an event routine shows its address and secret, takes a POST once per key, and a bot's automation_event starts it (GP-20)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    await openWorkspaceEntry(page, "Automations");
    await region(page).getByRole("button", { name: "New", exact: true }).click();
    await page.getByRole("dialog", { name: "What should happen?" }).getByRole("button", { name: "Set it up yourself" }).click();
    const editor = page.getByRole("dialog", { name: "New automation" });
    await editor.getByRole("radio", { name: "Event", exact: true }).click();
    await editor.getByRole("button", { name: /^Who does it: / }).click();
    await page.getByRole("menu").last().getByRole("menuitemcheckbox", { name: "Nova", exact: true }).click();
    await editor.getByLabel("Name", { exact: true }).fill("Deploy report");
    await editor.getByLabel("Event name").fill("deploy.done");
    await editor.getByLabel("What it does").fill("Report the deploy.");
    await editor.getByRole("button", { name: "Create" }).click();
    const card = region(page).getByRole("complementary", { name: "Deploy report" }).getByRole("region", { name: "Event address" });
    const address = await card.getByRole("textbox", { name: "Event address" }).inputValue();
    expect(address).toMatch(/\/events\/deploy\.done$/);
    await card.getByRole("button", { name: "Show secret" }).click();
    const secret = await card.getByLabel("Secret", { exact: true }).inputValue();
    gateway.script([{ text: "Deploy one reported." }]);
    const post = () => fetch(address, { method: "POST", headers: { authorization: `Bearer ${secret}`, "idempotency-key": "build-1", "content-type": "application/json" }, body: JSON.stringify({ sha: "abc" }) });
    expect((await post()).status).toBe(202);
    expect((await post()).status).toBe(200);
    await expect.poll(async () => (await snapshot(page)).runs.filter((run) => run.status === "done").length, { timeout: 30_000 }).toBe(1);
    await page.keyboard.press("Escape"); await page.keyboard.press("Escape");
    await sidebar(page).getByRole("button", { name: "Orin", exact: true }).click();
    gateway.script([{ calls: [{ name: "automation_event", arguments: { name: "deploy.done", id: "build-2" } }] }, { text: "Event sent." }, { text: "Deploy two reported." }]);
    await say(page, "tell the team the deploy is done");
    await expect(page.getByText("Event sent.")).toBeVisible({ timeout: 30_000 });
    await expect.poll(async () => (await snapshot(page)).runs.filter((run) => run.cause === "event" && run.status === "done").length, { timeout: 30_000 }).toBe(2);
  });
});
