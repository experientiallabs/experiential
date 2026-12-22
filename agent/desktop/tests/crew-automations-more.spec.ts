import { expect, test, type Page } from "@playwright/test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { MODELS, openWorkspaceEntry } from "./crew-helpers.js";
import { auto, botId, launchAuto, sidebar, snapshot, withAutoApp } from "./crew-auto-helpers.js";

test.setTimeout(240_000);

const region = (page: Page) => page.getByRole("region", { name: "Automations" });
async function newAutomation(page: Page, who = "Nova") {
  await openWorkspaceEntry(page, "Automations");
  await region(page).getByRole("button", { name: "New", exact: true }).click();
  await page.getByRole("dialog", { name: "What should happen?" }).getByRole("button", { name: "Set it up yourself" }).click();
  const editor = page.getByRole("dialog", { name: "New automation" });
  await editor.getByRole("button", { name: /^Who does it: / }).click();
  await page.getByRole("menu").last().getByRole("menuitemcheckbox", { name: who, exact: true }).click();
  return editor;
}
async function pick(page: Page, scope: ReturnType<Page["getByRole"]>, label: string, option: string) {
  await scope.getByRole("button", { name: new RegExp(`^${label}: `) }).click();
  await page.getByRole("menu").last().getByRole("menuitemcheckbox", { name: option, exact: true }).click();
}
async function connectFixture(page: Page, feedFile: string, bot: string) {
  await page.evaluate(([command, file]) => window.desktop.addCustomServer({ name: "Fixture", transport: "stdio", command: "node", args: [command!], env: { FIXTURE_FEED_FILE: file! } }, { enabled: true }),
    [resolve("tests/fixtures/stdio-mcp-server.mjs"), feedFile]);
  const fixture = () => page.evaluate(async () => (await window.desktop.connectors()).find((row) => row.name === "Fixture" && row.connectionId));
  await expect.poll(fixture, { timeout: 60_000 }).toBeTruthy();
  await page.evaluate(([id, connector]) => window.desktop.crew.setConnectors(id!, [connector!]), [bot, (await fixture())!.id]);
  // A change made outside the window shows once it reads its state again.
  await page.reload();
  await expect(sidebar(page).getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
}

test("Crew routines: Last day of the month, results to the Inbox too, and a routine's computer (GP-58)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const editor = await newAutomation(page);
    await pick(page, editor, "Repeat", "Monthly");
    await pick(page, editor, "Day of the month", "Last day");
    await expect(editor.getByText(/^Monthly on the last day at /)).toBeVisible();
    await editor.getByLabel("Name", { exact: true }).fill("Month close");
    await editor.getByLabel("What it does").fill("Close the month.");
    await editor.locator("summary", { hasText: "Options" }).click();
    await pick(page, editor, "Results go to", "The chat and your Inbox");
    await pick(page, editor, "Computer", "Private sandbox");
    await editor.getByRole("button", { name: "Create" }).click();
    const panel = region(page).getByRole("complementary", { name: "Month close" });
    await expect(panel).toContainText("The chat and your Inbox");
    gateway.script([{ text: "The month is closed.\nAll invoices sent." }]);
    await panel.getByRole("button", { name: "Run now" }).click();
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain('call computer_select with place \\"sandbox\\" first');
    await page.keyboard.press("Escape"); await page.keyboard.press("Escape");
    await page.keyboard.press("ControlOrMeta+Shift+I");
    await expect(page.getByRole("complementary", { name: "Inbox" })).toContainText("Month close: The month is closed.");
  });
});

test("Crew routines: Check now reads the app at once, and Your day sets up a daily brief in one click (GP-58)", async () => {
  await withAutoApp(async ({ page, root }) => {
    const nova = await botId(page, "Nova");
    const feedFile = join(root, "feed.txt");
    await writeFile(feedFile, "first");
    await connectFixture(page, feedFile, nova);
    const sources = await auto<{ tools: { name: string }[]; connectorId: string }[]>(page, "appSources", { kind: "bot", id: nova });
    await auto(page, "save", null, { kind: "app", name: "Inbox watch", instructions: "Say what changed.", chat: { kind: "bot", id: nova }, timeZone: "UTC",
      app: { connectorId: sources[0]!.connectorId, tool: sources[0]!.tools.find((tool) => tool.name.endsWith("list_messages"))!.name, args: {} } });
    await openWorkspaceEntry(page, "Automations");
    await region(page).getByRole("button", { name: /^Inbox watch, / }).click();
    const panel = region(page).getByRole("complementary", { name: "Inbox watch" });
    await panel.getByRole("button", { name: "Check now" }).click();
    await expect(panel).toContainText("Last checked");
    expect((await snapshot(page)).automations.find((entry) => entry.name === "Inbox watch")!.app!.lastDigest).toBeTruthy();
    await page.keyboard.press("Escape"); await page.keyboard.press("Escape");

    await sidebar(page).getByRole("button", { name: "Home", exact: true }).click();
    const day = page.getByRole("region", { name: "Your day" });
    await day.getByRole("button", { name: /^Brief me when I arrive/ }).click();
    await expect(region(page).getByRole("complementary", { name: "Daily brief" })).toContainText("When you come back after 6 hours away");
    await page.keyboard.press("Escape"); await page.keyboard.press("Escape");
    await sidebar(page).getByRole("button", { name: "Home", exact: true }).click();
    await expect(day.getByRole("button", { name: /^Brief me when I arrive/ })).toHaveCount(0);
    await expect(day.getByRole("button", { name: /^Prep my meetings/ })).toBeVisible();
  });
});

test("Crew routines: a goal the app was closed during picks up where it was when the app starts again (GP-58)", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-autofix-"));
  const gateway = await startFakeGateway([], MODELS);
  try {
    let { app, page } = await launchAuto(root, gateway);
    await page.getByRole("button", { name: "Create this crew" }).click();
    // The crew is made once its sidebar shows; reading the roster before that finds no bots.
    await expect(sidebar(page).getByRole("button", { name: "Nova", exact: true })).toBeVisible();
    const nova = await botId(page, "Nova");
    gateway.script([{ text: "Working on it.", delayMs: 20_000 }]);
    await auto(page, "startGoal", { kind: "bot", id: nova }, "Write the launch plan", { maxTurns: 5, maxCredits: 100, maxMinutes: 200 });
    await expect.poll(async () => (await snapshot(page)).goals.at(-1)?.status).toBe("working");
    await app.close();
    gateway.script([{ calls: [{ name: "goal_done", arguments: { summary: "Plan written." } }] }, { text: "Done." }]);
    ({ app, page } = await launchAuto(root, gateway));
    await expect.poll(async () => (await snapshot(page)).goals.at(-1)?.status, { timeout: 90_000 }).toBe("done");
    expect(JSON.stringify(gateway.completions().find((body) => JSON.stringify(body).includes("Pick it up where you were")) ?? null)).toContain("Write the launch plan");
    await app.close();
  } finally { await gateway.close(); await rm(root, { recursive: true, force: true }).catch(() => {}); }
});
