import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { execFile } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { McpClient, StdioTransport } from "@earendil-works/pi-mcp";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";

/**
 * The roster's guards and what a bot's work reads like on its row: archiving the Chief of Staff and
 * the last bot, a bot deletion's own card, held messages reaching a released member, one hand-off per
 * repeated task, bots made from the CLI and MCP showing at once, and queued (not paused) rows.
 */
test.describe.configure({ timeout: 240_000 });

const CLI = resolve("../dist/cli.js");
const sidebarOf = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const row = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name, exact: true });
/** A row whatever its state suffix (", working", ", queued"). */
const anyRow = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name: new RegExp(`^${name}(,|$)`) }).first();
const input = (page: Page) => page.getByRole("textbox", { name: "Message" });
async function message(page: Page, text: string) { await input(page).fill(text); await input(page).press("Enter"); }
/** Sends behind the running turn instead of into it (the queue key). */
async function queueMessage(page: Page, text: string) { await input(page).fill(text); await input(page).press(process.platform === "darwin" ? "Meta+Enter" : "Control+Enter"); }
const roster = (page: Page) => page.evaluate(() => window.desktop.crew.roster());
const idle = (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 60_000 }).toBe(0);
const toolResults = (body: Record<string, unknown>) => JSON.stringify((body.messages as { role: string }[]).filter((entry) => entry.role === "tool"));
async function rowMenu(page: Page, name: string, path: string[]) {
  await anyRow(page, name).click({ button: "right" });
  for (const item of path) await page.getByRole("menuitem", { name: item, exact: true }).click();
}

async function withCrew(body: (context: { app: ElectronApplication; page: Page; gateway: FakeGateway; root: string; errors: string[] }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-guards-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const errors: string[] = [];
    launched.page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(launched.page);
    await body({ app, page: launched.page, gateway, root, errors });
  } finally {
    await app?.close().catch(() => undefined);
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
}
/** Native confirmations answer their action button (Remove channel, Allow pairing). */
async function confirmNative(app: ElectronApplication) {
  await app.evaluate(({ dialog }) => { dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as never; });
}

test("Crew roster guards: archiving the Chief of Staff clears it, a lead and the last bot cannot be archived, and the menu says why", async () => {
  await withCrew(async ({ app, page, errors }) => {
    await rowMenu(page, "Wren", ["More", "Make Chief of Staff"]);
    const wrenId = (await roster(page)).bots.find((bot) => bot.name === "Wren")!.id;
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.settings())).chiefId).toBe(wrenId);
    await rowMenu(page, "Wren", ["More", "Archive"]);
    await expect(row(page, "Wren")).toHaveCount(0);
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.settings())).chiefId).toBeNull();

    // Nova leads Launch team: Archive is unavailable and says so.
    await anyRow(page, "Nova").click({ button: "right" });
    await page.getByRole("menuitem", { name: "More", exact: true }).click();
    const archive = page.getByRole("menuitem", { name: /^Archive/ });
    await expect(archive).toBeDisabled();
    await expect(archive).toContainText("Leads Launch team");
    await page.keyboard.press("Escape");
    await page.keyboard.press("Escape");

    // Without the channel, Nova is the last active bot once Orin is archived.
    await confirmNative(app);
    await rowMenu(page, "Launch team", ["Delete…"]);
    await expect(row(page, "Launch team")).toHaveCount(0);
    await rowMenu(page, "Orin", ["More", "Archive"]);
    await expect(row(page, "Orin")).toHaveCount(0);
    await anyRow(page, "Nova").click({ button: "right" });
    await page.getByRole("menuitem", { name: "More", exact: true }).click();
    await expect(page.getByRole("menuitem", { name: /^Archive/ })).toBeDisabled();
    await expect(page.getByRole("menuitem", { name: /^Archive/ })).toContainText("Your only active bot");
    await page.keyboard.press("Escape");
    await page.keyboard.press("Escape");
    expect((await roster(page)).bots.filter((bot) => bot.archivedAt === null).map((bot) => bot.name)).toEqual(["Nova"]);
    // The host refuses it too, for any caller.
    const refused = await page.evaluate(async (id) => window.desktop.crew.archiveBot(id, true).then(() => "archived", (error: Error) => error.message), (await roster(page)).bots.find((bot) => bot.name === "Nova")!.id);
    expect(refused).toContain("only active bot");
    expect(errors).toEqual([]);
  });
});

test("Crew roster guards: a lead's bot deletion asks on its own card every time, Keep keeps it, Delete offers Undo", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    await row(page, "Launch team").click();
    gateway.script([{ calls: [{ name: "propose_bot_deletion", arguments: { bot: "orin", reason: "Orin's research is done." } }] }, { text: "Kept." }]);
    await message(page, "Should we delete Orin?");
    const approval = page.getByRole("region", { name: "Tool approval" });
    // The card names the bot and the reason without opening Details, and has no chat-wide allow.
    await expect(approval).toContainText("Delete Orin?", { timeout: 30_000 });
    await expect(approval).toContainText("Nova asks because: Orin's research is done.");
    await expect(approval.getByRole("button", { name: "Allow for this chat" })).toHaveCount(0);
    await approval.getByRole("button", { name: "Keep", exact: true }).click();
    await expect(page.getByText("Kept.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(toolResults(gateway.completions().at(-1)!)).toContain("The user kept Orin.");
    expect((await roster(page)).bots.some((bot) => bot.name === "Orin")).toBe(true);

    // Asked again, the card comes again (nothing is remembered); Delete removes Orin with Undo.
    gateway.script([{ calls: [{ name: "propose_bot_deletion", arguments: { bot: "Orin", reason: "You asked twice." } }] }, { text: "Deleted it." }]);
    await message(page, "Yes, delete Orin");
    await expect(approval).toContainText("Delete Orin?", { timeout: 30_000 });
    await approval.getByRole("button", { name: "Delete", exact: true }).click();
    const toast = page.getByRole("status").filter({ hasText: "Deleted Orin" });
    await expect(toast).toBeVisible({ timeout: 30_000 });
    await expect(anyRow(page, "Orin")).toHaveCount(0);
    await toast.getByRole("button", { name: "Undo" }).click();
    await expect(anyRow(page, "Orin")).toBeVisible();
    await idle(page);
    expect(toolResults(gateway.completions().at(-1)!)).toContain("Orin was deleted.");
    expect(errors).toEqual([]);
  });
});

test("Crew roster guards: a released member reads what it missed once, and a repeated hand-off runs once", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    await page.evaluate(() => window.desktop.crew.invoke("rooms", "setRouting", { enabled: false }));
    await row(page, "Launch team").click();
    gateway.script([{ text: "Noted." }]);
    await message(page, "@orin stop for now");
    await expect(page.getByRole("region", { name: "Stopped members" })).toContainText("Orin");
    await expect(page.getByText("Noted.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    gateway.script([{ text: "Lead heard the deadline." }]);
    await message(page, "The deadline moved to FRIDAY-XYZ.");
    await expect(page.getByText("Lead heard the deadline.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    let mark = gateway.completions().length;
    gateway.script([{ text: "Orin is back." }]);
    await message(page, "@orin what do you think?");
    await expect(page.getByText("Orin is back.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const released = gateway.completions().slice(mark).map((body) => JSON.stringify(body.messages)).find((body) => body.includes("You were stopped (held)"));
    expect(released).toContain("FRIDAY-XYZ");
    await expect(page.getByRole("region", { name: "Stopped members" })).toHaveCount(0);
    mark = gateway.completions().length;
    gateway.script([{ text: "Orin again." }]);
    await message(page, "@orin anything else?");
    await expect(page.getByText("Orin again.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(gateway.completions().slice(mark).some((body) => JSON.stringify(body.messages).includes("You were stopped (held)"))).toBe(false);

    // The same task twice for Orin in one call: one hand-off card, and the lead reads which one was dropped.
    gateway.script([{ calls: [{ name: "subagent", arguments: { tasks: [{ task: "Research the European market.", agent: "orin" }, { task: "research the European market", agent: "orin" }] } }] },
      { text: "Orin: the market looks good." }, { text: "Lead wrap." }]);
    await message(page, "Research the market");
    const approval = page.getByRole("region", { name: "Tool approval" });
    await approval.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Lead wrap.")).toBeVisible({ timeout: 60_000 });
    await idle(page);
    await expect(page.getByRole("region", { name: "Handed to Orin" }).or(page.locator("[aria-label='Handed to Orin']"))).toHaveCount(1);
    expect(toolResults(gateway.completions().at(-1)!)).toContain("Task 2 repeats task 1 for orin, so it was not run.");
    expect(gateway.completions().filter((body) => JSON.stringify(body.messages).includes("European market")).length).toBe(2);
    expect(errors).toEqual([]);
  });
});

function cli(root: string, args: string[]): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((done) => {
    execFile(process.execPath, [CLI, "crew", ...args], { env: cliEnv(root), timeout: 90_000 },
      (error, stdout, stderr) => done({ code: error ? (typeof error.code === "number" ? error.code : 1) : 0, stdout, stderr }));
  });
}
function cliEnv(root: string): Record<string, string> {
  return { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_CREW_KEYCHAIN: "off" };
}

test("Crew roster guards: bots and channels made or deleted from the CLI and MCP show in the open window at once", async () => {
  await withCrew(async ({ app, page, root, errors }) => {
    await confirmNative(app);
    expect((await cli(root, ["login", "--name", "roster test"])).code).toBe(0);
    expect((await cli(root, ["new-bot", "Kit", "--role", "Tester"])).code).toBe(0);
    await expect(anyRow(page, "Kit")).toBeVisible({ timeout: 2_000 });
    const client = new McpClient({ name: "roster test", version: "1" });
    await client.connect(new StdioTransport({ command: process.execPath, args: [CLI, "crew", "mcp"], env: cliEnv(root) }));
    try {
      await client.callTool("create_channel", { name: "Desk", member_ids: ["Kit", "Wren"] });
      await expect(anyRow(page, "Desk")).toBeVisible({ timeout: 2_000 });
    } finally { await client.close(); }
    // Kit leads nothing (Desk's lead is the first member it named), so remove the channel first, then Kit.
    expect((await cli(root, ["channels", "delete", "Desk", "--yes"])).code).toBe(0);
    await expect(anyRow(page, "Desk")).toHaveCount(0, { timeout: 2_000 });
    expect((await cli(root, ["bots", "delete", "Kit", "--yes"])).code).toBe(0);
    await expect(anyRow(page, "Kit")).toHaveCount(0, { timeout: 2_000 });
    expect(errors).toEqual([]);
  });
});

test("Crew roster guards: a channel waiting for its busy lead reads Queued, apart from Paused, and a bot names work and queue together", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    await anyRow(page, "Nova").click();
    // One conversation at a time for Nova, through its settings.
    await page.evaluate(async () => { const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!; await window.desktop.crew.patchBot(nova.id, { settings: { threadLimit: 1 } }); });
    gateway.script([{ text: "Nova long job done.", delayMs: 8_000 }, { text: "Team answer." }]);
    await message(page, "Long job");
    await expect(row(page, "Nova, working")).toBeVisible({ timeout: 20_000 });
    await row(page, "Launch team").click();
    await message(page, "Team, please answer");
    const team = row(page, "Launch team, queued");
    await expect(team).toBeVisible({ timeout: 10_000 });
    await expect(team).toContainText("Queued");
    await expect(team.locator("[data-tone='queued']")).toBeVisible();
    await expect(page.getByText("Team answer.")).toBeVisible({ timeout: 60_000 });
    await expect(row(page, "Launch team")).toBeVisible({ timeout: 20_000 });
    await idle(page);

    // Paused reads Paused (muted), never Queued, even with a message held for it.
    await rowMenu(page, "Orin", ["Pause bot"]);
    await row(page, "Orin, paused").click();
    await message(page, "Hold this for later");
    const paused = row(page, "Orin, paused");
    await expect(paused).toContainText("Paused");
    await expect(paused).not.toContainText("Queued");
    await expect(paused.locator("[data-tone='queued']")).toHaveCount(0);

    // Working with a message queued behind it: the row says both.
    gateway.script([{ text: "First done.", delayMs: 6_000 }, { text: "Second done." }]);
    await anyRow(page, "Wren").click();
    await message(page, "First task");
    await expect(row(page, "Wren, working")).toBeVisible({ timeout: 20_000 });
    await queueMessage(page, "Second task");
    const both = row(page, "Wren, working, queued");
    await expect(both).toBeVisible({ timeout: 10_000 });
    // The line keeps the work; the queue is counted at the row's end.
    await expect(both.locator(".crew-sb-time[data-tone='queued']")).toHaveText("1 queued");
    await expect(page.getByText("Second done.")).toBeVisible({ timeout: 60_000 });
    expect(errors).toEqual([]);
  });
});

test("Crew roster guards: a folded queue keeps the next message and the one just sent in view", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    await anyRow(page, "Nova").click();
    gateway.script([{ text: "Busy for a while.", delayMs: 15_000 }, { text: "a" }, { text: "b" }, { text: "c" }, { text: "d" }]);
    await message(page, "Start");
    await expect(row(page, "Nova, working")).toBeVisible({ timeout: 20_000 });
    for (const text of ["Queued one", "Queued two", "Queued three", "Queued four"]) await queueMessage(page, text);
    const list = page.getByRole("region", { name: "Queued messages" });
    await expect(list.getByRole("listitem")).toHaveCount(2);
    await expect(list).toContainText("Queued one");
    await expect(list).toContainText("Queued four");
    await expect(list).not.toContainText("Queued two");
    await list.getByRole("button", { name: /Show all/ }).click();
    await expect(list.getByRole("listitem")).toHaveCount(4);
    await page.getByLabel("Stop", { exact: true }).first().click().catch(() => undefined);
    expect(errors).toEqual([]);
  });
});
