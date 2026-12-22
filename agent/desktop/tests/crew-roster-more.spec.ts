import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, rosterPath, starterCrew } from "./crew-helpers.js";
import { openBotSettings, openProfileTab } from "./crew-profile-tabs.js";

const sidebarOf = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const row = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name, exact: true });
async function message(page: Page, text: string) {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}
const roster = (page: Page) => page.evaluate(() => window.desktop.crew.roster());
const botId = async (page: Page, name: string) => (await roster(page)).bots.find((bot) => bot.name === name)!.id;
const text = (body: Record<string, unknown>) => JSON.stringify(body.messages);

test.describe.configure({ timeout: 240_000 });

async function start(testInfo: { outputPath(name: string): string }) {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-more-"));
  const gateway = await startFakeGateway([], MODELS);
  const { app } = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
  const page = await app.firstWindow();
  const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
  await starterCrew(page);
  void testInfo;
  return { root, gateway, app, page, errors };
}

test("Crew: message search, the inbox answers a question, and a follow-up steers the running turn", async ({}, testInfo) => {
  const { root, gateway, app, page, errors } = await start(testInfo);
  let electron: ElectronApplication | undefined = app;
  try {
    // A bot asks a question: it lands in the inbox, which answers it in its chat.
    gateway.script([{ calls: [{ name: "ask_user", arguments: { question: "Which quarter should the report cover?", options: ["Q1", "Q2"] } }] }]);
    await row(page, "Nova").click();
    await message(page, "Write the quarterly report");
    // The question is asked in the open chat, so the Inbox does not count it there; it does once the chat is left.
    await expect(page.getByText("Which quarter should the report cover?").first()).toBeVisible({ timeout: 30_000 });
    await expect(sidebarOf(page).getByRole("button", { name: /^Inbox, 1 waiting/ })).toHaveCount(0);
    await row(page, "Orin").click();
    await expect(sidebarOf(page).getByRole("button", { name: /^Inbox, 1 waiting/ })).toBeVisible({ timeout: 30_000 });
    await sidebarOf(page).getByRole("button", { name: /^Inbox/ }).click();
    const inbox = page.getByRole("complementary", { name: "Inbox" });
    // Asking a question never waits for an approval: the question itself is what lands in the inbox.
    await expect(inbox.getByRole("region", { name: "For you" })).toContainText("Which quarter should the report cover?", { timeout: 30_000 });
    await page.screenshot({ path: testInfo.outputPath("inbox-light.png") });
    await inbox.getByRole("region", { name: "For you" }).getByRole("button", { name: /Which quarter/ }).first().click();
    await inbox.getByRole("radio", { name: "Q2" }).check({ force: true });
    gateway.script([{ text: "Covering Q2. Draft is ready." }]);
    await inbox.getByRole("button", { name: "Send" }).click();
    await expect.poll(() => gateway.completions().length).toBeGreaterThanOrEqual(2);
    expect(text(gateway.completions().at(-1)!)).toContain("Q2");
    await sidebarOf(page).getByRole("button", { name: /^Nova(,|$)/ }).first().click();
    await expect(page.getByText("Covering Q2. Draft is ready.").first()).toBeVisible({ timeout: 30_000 });

    // Message search: the sidebar finds the answer's text and lands on it.
    await row(page, "Orin").click();
    await sidebarOf(page).getByRole("searchbox", { name: "Search" }).fill("draft is ready");
    const results = sidebarOf(page).getByRole("region", { name: "Messages" });
    await expect(results.getByRole("button").first()).toBeVisible({ timeout: 10_000 });
    await page.screenshot({ path: testInfo.outputPath("search-light.png") });
    await results.getByRole("button").first().click();
    await expect(page.locator("main > header")).toContainText("Nova");

    // A follow-up while the bot works goes into the running turn.
    gateway.script([{ text: "Halfway there.", delayMs: 4000 }, { text: "Done, with the chart too." }]);
    await message(page, "Add a summary table");
    await expect(page.getByRole("button", { name: "Stop", exact: true }).first()).toBeVisible();
    await page.getByRole("textbox", { name: "Message" }).fill("Also add a chart");
    // The chat's one send control: Enter goes into the running turn, More ways to send offers queue and restart.
    await expect(page.getByRole("button", { name: "More ways to send" })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("follow-up-light.png") });
    await page.getByRole("textbox", { name: "Message" }).press("Enter");
    await expect(page.getByText("Done, with the chart too.").first()).toBeVisible({ timeout: 30_000 });
    expect(text(gateway.completions().at(-1)!)).toContain("Also add a chart");
    expect(errors).toEqual([]);
  } finally {
    await electron?.close(); electron = undefined; await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew: holds in a channel, Chief of Staff, check before done and SOUL.md", async ({}, testInfo) => {
  const { root, gateway, app, page, errors } = await start(testInfo);
  try {
    // "@orin stop" stops Orin in the channel; it is skipped until resumed.
    gateway.script([{ text: "Noted, Orin sits this one out." }]);
    await row(page, "Launch team").click();
    await message(page, "@orin stop for now");
    await expect(page.getByRole("region", { name: "Stopped members" })).toContainText("Stopped by you: Orin");
    await expect(page.getByText("Noted, Orin sits this one out.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.tools)).not.toContain("orin (host");
    await page.screenshot({ path: testInfo.outputPath("holds-light.png") });
    await page.getByRole("button", { name: "Resume Orin" }).click();
    await expect(page.getByRole("region", { name: "Stopped members" })).toHaveCount(0);

    // The Chief of Staff can hand work to every other bot from its own chat.
    await row(page, "Wren").click({ button: "right" });
    await page.getByRole("menuitem", { name: "More", exact: true }).click();
    await page.getByRole("menuitem", { name: "Make Chief of Staff" }).click();
    gateway.script([{ text: "I'll coordinate." }]);
    await row(page, "Wren").click();
    await expect(page.locator("main > header")).toContainText("Chief of Staff");
    await message(page, "Plan the week");
    await expect(page.getByText("I'll coordinate.")).toBeVisible({ timeout: 30_000 });
    const chief = gateway.completions().at(-1)!;
    expect(JSON.stringify(chief.messages)).toContain("Chief of Staff");
    expect(JSON.stringify(chief.tools)).toContain("nova (host");

    // Check before done: a failed check sends the problems back once; the fixed answer passes.
    const nova = await botId(page, "Nova");
    await page.evaluate((id) => window.desktop.crew.patchBot(id, { settings: { checkWork: { enabled: true, checker: "model", model: "experiential-small" } } }), nova);
    gateway.script([{ text: "Here is the plan." }, { text: "FIX\n- It has no dates." }, { text: "Here is the plan, with dates." }, { text: "PASS" }]);
    await row(page, "Nova").click();
    await message(page, "Write the launch plan");
    await expect(page.getByText("Here is the plan, with dates.")).toBeVisible({ timeout: 60_000 });
    await expect.poll(() => gateway.completions().length, { timeout: 30_000 }).toBeGreaterThanOrEqual(6);
    const recent = gateway.completions().slice(-4);
    expect(recent[1]!.model).toBe("experiential-small");
    expect(text(recent[1]!)).toContain("Write the launch plan");
    expect(text(recent[2]!)).toContain("It has no dates.");
    expect(recent[3]!.model).toBe("experiential-small");

    // SOUL.md: an outside edit is noticed, and the file can win.
    await page.getByRole("button", { name: "Settings", exact: true }).click();
    const settings = page.getByLabel("Nova settings");
    const soulPath = join(dirname(await rosterPath(root)), "bots", nova, "SOUL.md");
    await openBotSettings(page, "Instructions");
    await expect.poll(() => readFile(soulPath, "utf8").catch(() => "")).toContain("You write, run and fix code.");
    await writeFile(soulPath, "You only write Rust, and you say so.\n");
    await openBotSettings(page, "Model");
    await openBotSettings(page, "Instructions");
    const conflict = page.getByRole("region", { name: "SOUL.md edited outside the app" });
    await expect(conflict).toBeVisible({ timeout: 10_000 });
    await page.screenshot({ path: testInfo.outputPath("soul-conflict-light.png") });
    await conflict.getByRole("button", { name: "Use the file" }).click();
    await expect.poll(async () => (await roster(page)).bots.find((bot) => bot.id === nova)!.personality).toBe("You only write Rust, and you say so.");
    await expect(settings.getByRole("button", { name: /^Undo change from/ }).first()).toBeVisible();
    await settings.getByRole("button", { name: /^Undo change from/ }).first().click();
    await expect.poll(async () => (await roster(page)).bots.find((bot) => bot.id === nova)!.personality).toContain("You write, run and fix code.");
    expect(errors).toEqual([]);
  } finally {
    await app.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew: thread folders and snooze, bulk delete, a local place and a shape avatar", async ({}, testInfo) => {
  const { root, gateway, app, page, errors } = await start(testInfo);
  try {
    const nova = await botId(page, "Nova");
    const make = () => page.evaluate((id) => window.desktop.crew.newThread(id), nova);
    const [first, second, third] = [await make(), await make(), await make()];
    await page.evaluate(async ({ chats }) => {
      for (const [index, chat] of chats.entries()) await window.desktop.crew.renameThread(chat, `Thread ${index + 1}`);
    }, { chats: [first, second, third] });
    await expect.poll(() => page.evaluate(async () => (await window.desktop.state()).conversations.filter((entry) => entry.title.startsWith("Thread ")).length)).toBe(3);
    const folder = await page.evaluate((id) => window.desktop.crew.saveFolder(id, { name: "Taxes", icon: "📁" }), nova);
    await page.evaluate(({ chat, folder }) => window.desktop.crew.setThreadMeta(chat, { folder }), { chat: first, folder: folder.id });
    await page.evaluate((chat) => window.desktop.crew.setThreadMeta(chat, { snooze: { until: Date.now() + 3_600_000 } }), second);
    await row(page, "Orin").click();
    await sidebarOf(page).getByRole("button", { name: "Show threads of Nova" }).click();
    const threads = sidebarOf(page).getByRole("group", { name: "Threads of Nova" });
    await expect(threads.getByRole("button", { name: /^Taxes, 1 thread/ })).toBeVisible();
    await expect(threads.getByRole("button", { name: "Thread 2", exact: true })).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("folders-light.png") });

    // Bulk delete from the Threads tab: one confirmation for both threads.
    await row(page, "Nova").click();
    await openProfileTab(page, "Threads");
    await page.getByRole("button", { name: "Select threads" }).click();
    await page.getByRole("checkbox", { name: "Thread 3" }).check();
    await page.getByRole("checkbox", { name: "Thread 1" }).check();
    await app.evaluate(({ dialog }) => { dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as never; });
    await page.getByRole("toolbar", { name: "Selected threads" }).getByRole("button", { name: "Delete", exact: true }).click();
    await expect.poll(async () => (await roster(page)).bots.find((bot) => bot.id === nova)!.threads.length).toBe(1);

    // A local place: a project folder on this computer, with its own tile.
    const folderPath = join(root, "site");
    await mkdir(folderPath, { recursive: true });
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [path] })) as never; }, folderPath);
    // Added the way a person does: New > Add a place…, choose the folder, Create.
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "New", exact: true }).click();
    await page.getByRole("menuitem", { name: "Add a place…" }).click();
    const adding = page.getByRole("dialog", { name: "Add a folder on this computer" });
    await adding.getByRole("button", { name: "Choose folder" }).click();
    await adding.getByRole("button", { name: "Create" }).click();
    await expect(adding).toHaveCount(0);
    // A new place opens at once; its tile again shows every place.
    await page.getByRole("navigation", { name: "Places" }).getByRole("button", { name: /^site/ }).click();
    const added = (await page.evaluate(() => window.desktop.crew.places())).places.find((place) => place.kind === "project");
    expect(added).toMatchObject({ kind: "project", name: "site", path: await realpath(folderPath) });
    await page.evaluate(({ id, path }) => window.desktop.crew.patchBot(id, { settings: { folder: { kind: "project", path } } }), { id: nova, path: added!.path! });
    await page.reload();
    const places = page.getByRole("navigation", { name: "Places" });
    await expect(places.getByRole("button", { name: /^site/ })).toBeVisible();
    await places.getByRole("button", { name: /^site/ }).click();
    await expect(row(page, "Nova")).toBeVisible();
    await expect(row(page, "Orin")).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("places-light.png") });
    await places.getByRole("button", { name: /^site/ }).click();
    await expect(row(page, "Orin")).toBeVisible();

    // A shape avatar of our own set.
    await row(page, "Nova").click();
    await page.getByRole("button", { name: "Settings", exact: true }).click();
    const settings = page.getByLabel("Nova settings");
    await openBotSettings(page, "Identity");
    await settings.getByRole("button", { name: "Change avatar" }).click();
    const picker = page.getByRole("dialog", { name: "Avatar" });
    await picker.getByRole("radiogroup", { name: "Shape" }).getByRole("radio", { name: "Hex" }).click();
    await picker.getByRole("radiogroup", { name: "Face" }).getByRole("radio", { name: "Happy" }).click();
    await page.screenshot({ path: testInfo.outputPath("avatar-shapes-light.png") });
    await expect.poll(async () => (await roster(page)).bots.find((bot) => bot.id === nova)!.avatar).toMatchObject({ kind: "shape", shape: "hex", face: "happy" });
    expect(errors).toEqual([]);
  } finally {
    await app.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
