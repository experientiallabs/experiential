import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";

/** GP-30: the Usage page's periods and CSV, a cap's 80% mark and what a reached cap stops, a short wait that resumes alone, and a bot's History and Vault. */
test.describe.configure({ timeout: 300_000 });

const sidebarOf = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const anyRow = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name: new RegExp(`^${name}(,|$)`) }).first();
const roster = (page: Page) => page.evaluate(() => window.desktop.crew.roster());
const idle = (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 60_000 }).toBe(0);
const openSettings = (app: ElectronApplication) => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
const settingsDialog = (page: Page) => page.getByRole("dialog", { name: "Settings", exact: true });

async function say(page: Page, text: string, reply: string) {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
  await expect(page.getByRole("main").getByText(reply)).toBeVisible({ timeout: 60_000 });
  await idle(page);
}

async function ledgerPath(dir: string): Promise<string | null> {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) { const found = await ledgerPath(path); if (found) return found; }
    else if (entry.name === "ledger.json") return path;
  }
  return null;
}

async function openUsage(app: ElectronApplication, page: Page) {
  await openSettings(app);
  await settingsDialog(page).getByRole("tab", { name: "Usage", exact: true }).click();
}
async function choosePeriod(page: Page, label: string) {
  const usage = settingsDialog(page).getByRole("region", { name: "Period" });
  await usage.getByRole("button", { name: /^Period: / }).click();
  await page.getByRole("menuitemcheckbox", { name: label, exact: true }).or(page.getByRole("menuitem", { name: label, exact: true })).click();
}

test("Crew usage: a period picks the runs it counts, the CSV holds only them, and an empty period says so", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-usage-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    await starterCrew(launched.page);
    await anyRow(launched.page, "Nova").click();
    for (const [index, word] of ["one", "two", "three"].entries()) {
      gateway.script([{ text: `Reply ${word}.`, cost: 0.02 }]);
      await say(launched.page, `Message ${index + 1}`, `Reply ${word}.`);
    }
    // The ledger is written a moment after each charge: wait until all three are on disk.
    let path: string | null = null;
    await expect.poll(async () => {
      path = await ledgerPath(join(root, "app"));
      if (!path) return 0;
      return (JSON.parse(await readFile(path, "utf8")) as { runs: Array<{ credits: number }> }).runs.reduce((sum, run) => sum + run.credits, 0);
    }).toBeCloseTo(6);
    await app.close();
    app = undefined;
    // The three runs move to yesterday; a fourth comes today.
    if (!path) throw new Error("No spend ledger.");
    const ledger = JSON.parse(await readFile(path, "utf8")) as { runs: Array<{ startedAt: number; endedAt?: number }> };
    expect(ledger.runs).toHaveLength(3);
    for (const run of ledger.runs) { run.startedAt -= 86_400_000; if (run.endedAt) run.endedAt -= 86_400_000; }
    await writeFile(path, JSON.stringify(ledger));
    launched = await launchCrew(root, gateway, (page) => expect(sidebarOf(page)).toBeVisible());
    app = launched.app;
    const page = launched.page;
    await anyRow(page, "Nova").click();
    gateway.script([{ text: "Reply four.", cost: 0.05 }]);
    await say(page, "Message 4", "Reply four.");

    await openUsage(app, page);
    const settings = settingsDialog(page);
    const totals = settings.getByRole("group", { name: "Credits used in this period" });
    await choosePeriod(page, "Last 7 days");
    await expect(totals).toContainText(/Runs\s*4/);
    if (new Date().getDate() > 1) {
      await choosePeriod(page, "This month");
      await expect(totals).toContainText(/Runs\s*4/);
    }
    await choosePeriod(page, "Today");
    await expect(totals).toContainText(/Runs\s*1/);
    await expect(totals).toContainText("5");
    await expect(settings.getByRole("group", { name: "By bot" })).toContainText("Nova");
    await expect(settings.getByRole("group", { name: "By model" })).toContainText("experiential-large");
    // Yesterday spent 6, today 5: the page says how today compares.
    await expect(settings.getByRole("region", { name: "Period" })).toContainText("17% less than the period before.");

    // Export CSV: only today's run.
    const csv = join(root, "today.csv");
    await app.evaluate(({ dialog }, target) => { dialog.showSaveDialog = (async () => ({ canceled: false, filePath: target })) as unknown as typeof dialog.showSaveDialog; }, csv);
    await settings.getByRole("button", { name: "Export CSV" }).click();
    await expect(settings.getByText("Saved.")).toBeVisible();
    const lines = (await readFile(csv, "utf8")).trim().split("\n");
    expect(lines).toHaveLength(2);
    expect(lines[1]).toContain("Nova");
    expect(lines[1]).toContain("5.0000");

    await choosePeriod(page, "Last 90 days");
    await expect(totals).toContainText(/Runs\s*4/);
    if (new Date().getDate() > 2) {
      await choosePeriod(page, "Last month");
      await expect(settings.getByText("Nothing spent in this period.")).toBeVisible();
      await expect(settings.getByRole("button", { name: "Export CSV" })).toHaveCount(0);
    }
  } finally {
    await app?.close().catch(() => undefined);
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});

async function withCrew(body: (context: { app: ElectronApplication; page: Page; gateway: FakeGateway; errors: string[] }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-usage-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const errors: string[] = [];
    launched.page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(launched.page);
    await body({ app, page: launched.page, gateway, errors });
  } finally {
    await app?.close().catch(() => undefined);
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
}

test("Crew usage: a cap reads amber at 90%, and with Unattended work only the person's message still goes over it", async () => {
  await withCrew(async ({ app, page, gateway, errors }) => {
    await anyRow(page, "Nova").click();
    await openUsage(app, page);
    const settings = settingsDialog(page);
    await settings.getByRole("button", { name: "Edit: Spend cap for Nova" }).click();
    const editor = settings.getByRole("form", { name: "Spend cap for Nova" });
    await editor.getByRole("textbox", { name: "Credits" }).fill("10");
    await editor.getByRole("button", { name: "Set" }).click();
    await page.keyboard.press("Escape");

    gateway.script([{ text: "That cost nine.", cost: 0.09 }]);
    await say(page, "Spend a little", "That cost nine.");
    await openUsage(app, page);
    await expect(settings.getByRole("meter", { name: "Spend cap for Nova" })).toHaveAttribute("data-state", "near");
    await expect(settings.getByText(/9 of 10 credits used\. At 90%/)).toBeVisible();
    // A reached cap stops only work nobody is waiting on.
    await settings.getByRole("button", { name: "What a reached cap stops: Everything" }).click();
    await page.getByRole("menuitemcheckbox", { name: "Unattended work only" }).or(page.getByRole("menuitem", { name: "Unattended work only" })).click();
    await expect(settings.getByText("Routines and hand-offs wait; your own messages still go.")).toBeVisible();
    await page.keyboard.press("Escape");

    gateway.script([{ text: "Now over the cap.", cost: 0.02 }]);
    await say(page, "Spend a bit more", "Now over the cap.");
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.invoke("shell", "status")) as { bots: Record<string, { hold: string | null }> }).bots[(await roster(page)).bots.find((bot) => bot.name === "Nova")!.id]!.hold).toBe("cap");
    // The person's own message still goes.
    gateway.script([{ text: "Still answering you." }]);
    await say(page, "Are you there?", "Still answering you.");
    // The composer still says the cap is reached, with nothing waiting behind it.
    await expect(page.getByRole("status", { name: "Waiting messages" })).toContainText("Nova reached its spend cap");
    await expect(page.getByRole("status", { name: "Waiting messages" })).not.toContainText("wait");
    await openUsage(app, page);
    await expect(settings.getByText(/Reached: 11(\.\d+)? of 10 credits\. Routines and hand-offs wait; your messages still go\.$/)).toBeVisible();
    expect(errors).toEqual([]);
  });
});

test("Crew usage: a gateway that asks to wait 2 seconds gets the turn back on its own", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    await anyRow(page, "Nova").click();
    gateway.script([{ status: 429, error: "Rate limit reached.", headers: { "retry-after": "2" } }, { text: "Back after the wait." }]);
    const started = Date.now();
    await say(page, "Hello", "Back after the wait.");
    expect(Date.now() - started).toBeGreaterThanOrEqual(1_500);
    expect(gateway.completions().length).toBeGreaterThanOrEqual(2);
    expect(errors).toEqual([]);
  });
});

test("Crew usage: History names who changed the instructions and Undo restores them; Vault lists only what the bot may use", async () => {
  await withCrew(async ({ page, errors }) => {
    const bots = (await roster(page)).bots;
    const nova = bots.find((bot) => bot.name === "Nova")!, orin = bots.find((bot) => bot.name === "Orin")!;
    await anyRow(page, "Nova").click();
    await openBotSettings(page, "Instructions");
    const settings = page.locator("aside.crew-settings");
    const field = settings.getByRole("textbox", { name: "Standing instructions" });
    await field.fill("Answer in short lines.");
    await field.press("Tab");
    await expect.poll(async () => (await roster(page)).bots.find((bot) => bot.id === nova.id)!.personality).toBe("Answer in short lines.");

    await openBotSettings(page, "History");
    const history = settings.getByRole("list", { name: "History" });
    const row = history.getByRole("listitem").filter({ hasText: "You · Instructions" });
    await expect(row).toHaveCount(1);
    await row.getByRole("button", { name: /^Undo the change from/ }).click();
    await expect.poll(async () => (await roster(page)).bots.find((bot) => bot.id === nova.id)!.personality).toBe(nova.personality);

    // A secret only Orin may use (setup through the host; the tab is what is under test).
    await page.evaluate((id) => window.desktop.crew.invoke("shell", "saveSecret", { name: "ORIN_TOKEN", value: "orin-only-value", bots: [id] }), orin.id);
    await openBotSettings(page, "Vault");
    await expect(settings.getByText("Nothing this bot can use yet.")).toBeVisible();
    await anyRow(page, "Orin").click();
    await openBotSettings(page, "Vault");
    await expect(settings.getByRole("region", { name: "Secrets it may use" })).toContainText("ORIN_TOKEN");
    await expect(settings.getByText("orin-only-value")).toHaveCount(0);
    expect(errors).toEqual([]);
  });
});

test("Crew usage: runs group by bot, a heatmap names the busiest hour, and a bot panel's Automations shows its count and run log", async () => {
  await withCrew(async ({ app, page, gateway, errors }) => {
    const nova = (await roster(page)).bots.find((bot) => bot.name === "Nova")!;
    await page.evaluate(async (id) => {
      await window.desktop.crew.invoke("automations", "save", null, { name: "Daily brief", instructions: "Brief me.", chat: { kind: "bot", id }, schedule: { kind: "daily", time: "09:00" }, timeZone: "UTC" });
      await window.desktop.crew.invoke("automations", "save", null, { name: "Weekly review", instructions: "Review.", chat: { kind: "bot", id }, schedule: { kind: "daily", time: "17:00" }, timeZone: "UTC" });
    }, nova.id);
    await anyRow(page, "Nova").click();
    gateway.script([{ text: "Nova spent some.", cost: 0.04 }]);
    await say(page, "Spend", "Nova spent some.");
    await anyRow(page, "Orin").click();
    gateway.script([{ text: "Orin spent more.", cost: 0.07 }]);
    await say(page, "Spend more", "Orin spent more.");

    await openUsage(app, page);
    const settings = settingsDialog(page);
    await expect(settings.getByRole("group", { name: "When the credits went" }).getByRole("img")).toHaveAttribute("aria-label", /^Busiest: .+ at .+, 11$/);
    await settings.getByRole("button", { name: "Group by: No grouping" }).click();
    await page.getByRole("menuitemcheckbox", { name: "Bot", exact: true }).or(page.getByRole("menuitem", { name: "Bot", exact: true })).click();
    const groups = settings.locator(".crew-usage-group");
    await expect(groups).toHaveCount(2);
    await expect(groups.first()).toContainText("Orin");
    await expect(groups.nth(1)).toContainText("Nova");
    await page.keyboard.press("Escape");

    // The panel's Automations: the count and Runs, which opens the run log of Nova's automations only.
    await anyRow(page, "Nova").click();
    const panel = page.getByRole("complementary", { name: "Nova panel" });
    await expect(panel.getByLabel("2 automations")).toBeVisible();
    await panel.getByRole("button", { name: "Runs", exact: true }).click();
    await expect(page.getByRole("radio", { name: "Runs" }).or(page.getByRole("tab", { name: "Runs" })).first()).toBeVisible();
    expect(errors).toEqual([]);
  });
});

test("Crew usage: a plan limit that resets in about a minute resumes the turn on its own", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    await anyRow(page, "Nova").click();
    // Over the runner's own one-minute retry: the card waits for the reset and then runs the turn again.
    gateway.script([{ status: 429, error: "free_limit_reached: You used today's free allowance.", headers: { "retry-after": "62" } }, { text: "Back after the reset." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("One more");
    await input.press("Enter");
    const card = page.getByRole("status", { name: "Daily plan limit reached" });
    await expect(card).toBeVisible({ timeout: 30_000 });
    await expect(card).toContainText("Resumes on its own at");
    await expect(page.getByRole("main").getByText("Back after the reset.")).toBeVisible({ timeout: 90_000 });
    expect(errors).toEqual([]);
  });
});
