import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { idle, say, withCrew } from "./crew-chat-helpers.js";

const failing = { calls: [{ name: "bash", arguments: { command: "exit 3" } }] };
const openSettings = (app: ElectronApplication) => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
const settings = (page: Page) => page.getByRole("dialog", { name: "Settings", exact: true });

test("Crew health: three identical failing calls are one retry loop that opens its chat, and a second scan adds nothing", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway, app) => {
    gateway.script([failing, failing, failing, { text: "Gave up." }]);
    await say(page, "Run the check");
    // The first command asks; allowed for this chat, the same command runs again without asking.
    await page.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("Gave up.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    // Somewhere else, so the link visibly moves to Nova's chat.
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Orin", exact: true }).click();
    await openSettings(app);
    await settings(page).getByRole("tab", { name: "Help", exact: true }).click();
    await expect(settings(page).getByRole("tabpanel")).toContainText("Issues found: 1");
    await settings(page).getByRole("tabpanel").getByRole("button", { name: "Open", exact: true }).last().click();
    const dialog = page.getByRole("dialog", { name: "Health check" });
    const issues = dialog.getByRole("list", { name: "Health check" }).getByRole("listitem");
    await expect(issues).toHaveCount(1);
    await expect(issues.first()).toContainText("Retry loop");
    await expect(issues.first()).toContainText("Nova · bash failed 3 times");
    await dialog.getByRole("button", { name: "Scan now" }).click();
    await expect(dialog.getByRole("status")).toHaveText("Nothing new");
    await expect(issues).toHaveCount(1);
    await issues.first().getByRole("button", { name: "Open chat" }).click();
    await expect(settings(page)).toHaveCount(0);
    await expect(page.locator("main > header")).toContainText("Nova");
  });
});

test("Crew diagnostics: a routed channel message is a decision with its certainty, exported as CSV; start time and processes", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway, app) => {
    await page.evaluate(async () => {
      const team = (await window.desktop.crew.roster()).channels.find((channel) => channel.name === "Launch team")!;
      await window.desktop.crew.saveChannel(team.id, { name: team.name, leadId: team.leadId, memberIds: team.memberIds, responder: "auto" });
    });
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Launch team", exact: true }).click();
    gateway.script([{ text: '{"choice":"orin","probability":0.82}' }, { text: "Orin here." }]);
    await say(page, "who knows the numbers?");
    await expect(page.getByText("Orin here.")).toBeVisible({ timeout: 30_000 });
    await idle(page);

    await openSettings(app);
    // Diagnostics' sections are Advanced.
    await settings(page).getByRole("switch", { name: "Advanced mode" }).check();
    await settings(page).getByRole("tab", { name: "Health details", exact: true }).click();
    const panel = settings(page).getByRole("tabpanel");
    const decisions = panel.getByRole("list", { name: "Decisions" });
    await expect(decisions).toContainText("Routed to Orin (0.82)");
    // The per-bot filter: Wren made no decisions.
    await panel.getByRole("button", { name: /^Show decisions for/ }).click();
    await page.getByRole("menuitemcheckbox", { name: "Wren" }).click();
    await expect(panel.getByText("No decisions yet.")).toBeVisible();
    await panel.getByRole("button", { name: /^Show decisions for/ }).click();
    await page.getByRole("menuitemcheckbox", { name: "Orin" }).click();
    await expect(decisions).toContainText("Routed to Orin (0.82)");
    // Downloads land in a folder of the test's own (never the computer's Downloads).
    const home = join(await app.evaluate(({ app: electronApp }) => electronApp.getPath("userData")), "test-downloads");
    await mkdir(home, { recursive: true });
    await app.evaluate(({ app: electronApp, shell }, folder) => { electronApp.setPath("downloads", folder); shell.showItemInFolder = (() => {}) as never; }, home);
    await panel.getByRole("button", { name: "Export CSV" }).click();
    await expect.poll(async () => (await readdir(home).catch(() => [] as string[])).filter((name) => name.endsWith(".csv"))).toHaveLength(1);
    const file = (await readdir(home)).find((name) => name.endsWith(".csv"))!;
    const csv = await readFile(join(home, file), "utf8");
    expect(csv.split("\n")[0]).toBe("when,kind,bot,detail");
    expect(csv).toContain(",route,Orin,Routed to Orin (0.82)");

    // Performance: how long the start took, and the app's processes.
    await expect(panel.getByRole("row").filter({ hasText: "App" }).first()).toBeVisible();
    await expect(panel).toContainText(/Started in\s*\d+(\.\d)? s/);
    // The saved decisions keep ids and numbers, never names or message text.
    const saved = await readFile(join(await app.evaluate(({ app: electronApp }) => electronApp.getPath("userData")), "crew", "health", "decisions.json"), "utf8");
    expect(saved).not.toContain("Orin");
    expect(saved).not.toContain("numbers");
  });
});

test("Crew diagnostics: a bot's screenshots cache shows its size, is refused while the bot works, and clears", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway, app) => {
    const nova = await page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!.conversationId);
    const data = await app.evaluate(({ app: electronApp }) => electronApp.getPath("userData"));
    const folder = join(data, "crew", "computer", "frames", nova);
    await mkdir(folder, { recursive: true });
    await writeFile(join(folder, "f-1.png"), Buffer.alloc(3 * 1024));
    gateway.script([{ text: "Slow.", delayMs: 20_000 }]);
    await say(page, "Take a while");
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible({ timeout: 15_000 });
    await openSettings(app);
    await settings(page).getByRole("switch", { name: "Advanced mode" }).check();
    await settings(page).getByRole("tab", { name: "Health details", exact: true }).click();
    const panel = settings(page).getByRole("tabpanel");
    await expect(panel).toContainText("Nova · Screenshots");
    await expect(panel).toContainText("3 KB");
    const clear = panel.getByRole("button", { name: "Clear Nova's Screenshots" });
    await clear.click();
    await expect(panel.getByRole("alert")).toHaveText("Nova is working. Clear its cache when it is done.");
    await expect.poll(() => readdir(folder).catch(() => [] as string[])).toEqual(["f-1.png"]);
    await expect(page.getByText("Slow.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await clear.click();
    await expect(panel.getByRole("button", { name: "Clear Nova's Screenshots" })).toBeDisabled();
    await expect.poll(() => readdir(folder).catch(() => null)).toBeNull();
  });
});
