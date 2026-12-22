import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway, type FakeTurn } from "../../src/testing/fake-gateway.js";
import { launchCrew, newFromMenu, starterCrew } from "./crew-helpers.js";
import { openChannelSettings } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small", "experiential-medium"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
type Message = { role: string; content: unknown };
const systemOf = (body: Record<string, unknown>) => { const content = (body.messages as Message[])[0]?.content; return typeof content === "string" ? content : JSON.stringify(content); };
const lastUser = (body: Record<string, unknown>) => JSON.stringify((body.messages as Message[]).findLast((message) => message.role === "user")?.content);
const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const input = (page: Page) => page.getByRole("textbox", { name: "Message" });
type Summary = { conversationId: string; title: string; closedAt?: number; closing?: string; main: boolean };
const threads = (page: Page, name = "Launch team") => page.evaluate(async (name) => {
  const channel = (await window.desktop.crew.roster()).channels.find((entry) => entry.name === name)!;
  return await window.desktop.crew.invoke("rooms", "threads", channel.id) as Summary[];
}, name);
const roomState = (page: Page, name = "Launch team") => page.evaluate(async (name) => {
  const channel = (await window.desktop.crew.roster()).channels.find((entry) => entry.name === name)!;
  return await window.desktop.crew.invoke("rooms", "state", channel.id) as { working: boolean; rows: { kind: string; text: string }[]; goals: { status: string; detail: string }[] };
}, name);

/** Starts Crew with the starter crew, each bot on its own model and thread titles from the first line (no routing model). */
async function withCrew(body: (context: { app: ElectronApplication; page: Page; gateway: FakeGateway; root: string; errors: string[] }) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-rooms-more-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    await page.setViewportSize({ width: 1500, height: 1000 });
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(page);
    await page.evaluate(async () => {
      const models: Record<string, string> = { Nova: "experiential-large", Orin: "experiential-small", Wren: "experiential-medium" };
      for (const bot of (await window.desktop.crew.roster()).bots) await window.desktop.crew.saveBot(bot.id, { name: bot.name, role: bot.role, personality: bot.personality, model: models[bot.name]!, color: bot.color });
      await window.desktop.crew.invoke("rooms", "setRouting", { enabled: false });
    });
    await body({ app, page, gateway, root, errors });
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
}
async function idle(page: Page, name = "Launch team") {
  await expect.poll(async () => (await roomState(page, name)).working, { timeout: 30_000 }).toBe(false);
  await expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 30_000 }).toBe(0);
}
/** Sends a message, allows every tool approval for this chat as a person would, and waits for the channel to settle. */
async function sendAllowing(page: Page, gateway: FakeGateway, text: string, turns: FakeTurn[], name = "Launch team"): Promise<Record<string, unknown>[]> {
  const before = gateway.completions().length;
  gateway.script(turns);
  await input(page).fill(text);
  await input(page).press("Enter");
  const review = page.getByRole("region", { name: "Tool approval" });
  const end = Date.now() + 40_000;
  while (Date.now() < end) {
    if (await review.count()) { await review.getByRole("button", { name: "Allow for this chat" }).click().catch(() => {}); continue; }
    if (gateway.completions().length - before >= turns.length && !(await roomState(page, name)).working) break;
    await page.waitForTimeout(200);
  }
  await idle(page, name);
  return gateway.completions().slice(before);
}

test("Crew channel threads: a bot renames a thread it titled itself, and close_thread closes the thread", async () => {
  test.setTimeout(180_000);
  await withCrew(async ({ page, gateway }) => {
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    // Nova starts a thread with its own title; the post there wakes the lead in that thread.
    await sendAllowing(page, gateway, "Open a pricing thread", [
      { calls: [{ name: "start_thread", arguments: { title: "Pricing", text: "Price review" } }] },
      { text: "Opened it." },
      { text: "Reviewing prices." },
    ]);
    const pricing = (await threads(page)).find((thread) => thread.title === "Pricing");
    expect(pricing).toBeTruthy();
    // B8: the bot set that title, so the bot may rename it.
    const renamed = await sendAllowing(page, gateway, "Rename it", [
      { calls: [{ name: "rename_thread", arguments: { thread_id: pricing!.conversationId, title: "Pricing tiers" } }] },
      { text: "Renamed." },
    ]);
    expect(JSON.stringify(renamed.at(-1)!.messages)).not.toContain("The user titled this thread");
    await expect.poll(async () => (await threads(page)).find((thread) => thread.conversationId === pricing!.conversationId)?.title).toBe("Pricing tiers");

    // B5: in that thread, the lead closes it; the turn's end closes it for real.
    await page.getByRole("button", { name: /^Thread: Main/ }).click();
    await page.getByRole("menu", { name: "Threads" }).getByRole("menuitemcheckbox", { name: "Pricing tiers" }).click();
    await sendAllowing(page, gateway, "We are done here", [{ calls: [{ name: "close_thread", arguments: {} }] }, { text: "Closing." }]);
    await expect(page.locator("main").getByText("Nova closed this thread.")).toBeVisible({ timeout: 15_000 });
    const closed = (await threads(page)).find((thread) => thread.conversationId === pricing!.conversationId)!;
    expect(closed.closedAt).toEqual(expect.any(Number));
    expect(closed.closing).toBeUndefined();
  });
});

test("Crew channels: Work until done starts the team goal run, and the panel edits the channel's instructions", async () => {
  test.setTimeout(180_000);
  await withCrew(async ({ page, gateway }) => {
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    // Instructions edited from the channel panel reach the next turn.
    const panel = page.getByRole("complementary", { name: /Launch team/ });
    await panel.getByRole("button", { name: "Edit instructions" }).click();
    const area = page.getByRole("textbox", { name: "Instructions for every bot in this channel" });
    await area.fill("Always answer in one sentence.");
    await area.press("ControlOrMeta+Enter");
    await expect.poll(() => page.evaluate(async () => (await window.desktop.crew.roster()).channels[0]!.instructions)).toBe("Always answer in one sentence.");
    await expect(panel).toContainText("Always answer in one sentence.");

    // + > Work until done in a channel is Finish together: the coordinator hands steps to members.
    await page.getByRole("button", { name: "Add", exact: true }).click();
    await page.getByRole("menu").getByRole("menuitemcheckbox", { name: /Work until done/ }).click();
    const run = await sendAllowing(page, gateway, "ship the launch page", [
      { text: 'Orin drafts it. <crew-goal>{"status":"continue","next":"Orin","instruction":"draft the launch page"}</crew-goal>' },
      { text: "Drafted the page." },
      { text: 'Done. <crew-goal>{"status":"completed","detail":"The page is ready"}</crew-goal>' },
    ]);
    expect(run).toHaveLength(3);
    expect(systemOf(run[0]!)).toContain("You coordinate a bounded team goal run");
    expect(systemOf(run[0]!)).toContain("Always answer in one sentence.");
    expect(run[1]!.model).toBe("experiential-small");
    expect(lastUser(run[1]!)).toContain("draft the launch page");
    for (const body of run) expect(lastUser(body)).not.toContain("(Work until this goal is complete");
    expect((await roomState(page)).goals.at(-1)).toMatchObject({ status: "completed", detail: "The page is ready" });
    await expect(page.getByText("<crew-goal>")).toHaveCount(0);
  });
});

test("Crew channels: the working folder shows on Room settings, changes there, and a deleted folder refuses a run", async () => {
  test.setTimeout(180_000);
  await withCrew(async ({ app, page, gateway, root }) => {
    const site = join(root, "site"), next = join(root, "site-next");
    await mkdir(site); await mkdir(next);
    const pick = (path: string) => app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [path] })) as typeof dialog.showOpenDialog; }, path);
    await pick(site);
    await newFromMenu(page, "New channel");
    const dialog = page.getByRole("dialog", { name: "New channel" });
    await dialog.getByRole("textbox", { name: "Channel name" }).fill("Site team");
    await dialog.getByRole("button", { name: "More", exact: true }).click();
    await dialog.getByRole("button", { name: "Choose project folder" }).click();
    await expect(dialog).toContainText("site");
    await dialog.getByRole("button", { name: "Create channel" }).click();
    await sidebar(page).getByRole("button", { name: "Site team", exact: true }).click();

    // U9: Room settings show where it works, with Change and Show in folder.
    await openChannelSettings(page, "Folder");
    const folder = page.locator("aside.crew-settings").getByRole("region", { name: "Folder", exact: true });
    await expect(folder).toContainText("site");
    await expect(folder.getByRole("button", { name: "Show in folder" })).toBeVisible();

    // C-377: Change moves the channel; the next turn works there.
    await pick(next);
    await app.evaluate(({ dialog }) => { dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as typeof dialog.showMessageBox; });
    await folder.getByRole("button", { name: "Change...", exact: true }).click();
    // A folder used before is offered first; another one comes from the picker.
    await page.getByRole("menu", { name: "Working folder" }).getByRole("menuitem", { name: "Choose a folder...", exact: true }).click();
    await expect(folder).toContainText("site-next");
    await expect.poll(() => page.evaluate(async () => (await window.desktop.crew.roster()).channels.find((channel) => channel.name === "Site team")!.folder))
      .toMatchObject({ kind: "project", path: next });
    await sendAllowing(page, gateway, "Make the home page", [{ calls: [{ name: "write", arguments: { path: "index.html", content: "<h1>Site</h1>\n" } }] }, { text: "Page ready." }], "Site team");
    expect(await readFile(join(next, "index.html"), "utf8")).toBe("<h1>Site</h1>\n");

    // A deleted folder: the message is refused with a row, and no model call starts.
    await rm(next, { recursive: true, force: true });
    const before = gateway.completions().length;
    await input(page).fill("Add an about page");
    await input(page).press("Enter");
    await expect(page.locator("main").getByText(/folder .*site-next no longer exists/)).toBeVisible({ timeout: 15_000 });
    await page.waitForTimeout(1000);
    expect(gateway.completions().length).toBe(before);
  });
});

test("Crew channels: a hand-off another department refuses shows as a refused card with its reason", async () => {
  test.setTimeout(120_000);
  await withCrew(async ({ page, gateway }) => {
    await page.evaluate(async () => {
      const bots = Object.fromEntries((await window.desktop.crew.roster()).bots.map((bot) => [bot.name, bot.id]));
      await window.desktop.crew.invoke("departments", "create", "Research", [bots.Orin, bots.Wren]);
    });
    await sidebar(page).getByRole("button", { name: "Orin", exact: true }).first().click();
    await sendAllowing(page, gateway, "Ask Nova to check the build", [{ calls: [{ name: "hand_off", arguments: { bot: "Nova", task: "Check the build." } }] }, { text: "Could not reach Nova." }], "Launch team");
    const card = page.getByRole("region", { name: "Couldn't reach Nova" }).or(page.getByLabel("Couldn't reach Nova")).first();
    await expect(card).toBeVisible({ timeout: 15_000 });
    await expect(card).toContainText("Refused");
    await card.getByText("Details").click();
    await expect(card).toContainText("each department works on its own");
  });
});
