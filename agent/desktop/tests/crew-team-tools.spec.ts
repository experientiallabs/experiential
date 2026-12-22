import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";

/** GP-37: a bot's own chat starts a thread that reports back, files it in a folder, and a lead changes a teammate's skill by the person's setting. */
test.describe.configure({ timeout: 240_000 });

const sidebarOf = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const anyRow = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name: new RegExp(`^${name}(,|$)`) }).first();
const roster = (page: Page) => page.evaluate(() => window.desktop.crew.roster());
const idle = (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 60_000 }).toBe(0);
const toolResults = (gateway: FakeGateway) => gateway.completions().flatMap((request) => (request.messages as { role: string; content: unknown }[]).filter((entry) => entry.role === "tool").map((entry) => JSON.stringify(entry.content)));

async function withCrew(body: (context: { app: ElectronApplication; page: Page; gateway: FakeGateway; errors: string[] }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-team-tools-"));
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

async function say(page: Page, text: string, reply: string) {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
  await expect(page.getByRole("main").getByText(reply)).toBeVisible({ timeout: 60_000 });
  await idle(page);
}

test("Crew team tools: start_thread reports back to the bot's chat, and chat_folders files the thread", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    await anyRow(page, "Nova").click();
    // Nova starts a thread on the small model and waits for it; the thread answers; Nova goes on with its answer.
    gateway.script([
      { calls: [{ name: "start_thread", arguments: { title: "Second opinion", message: "Look at the plan again.", model: "experiential-small", report_back: true } }] },
      { text: "A second look: the plan holds." },
      { text: "The second opinion agrees." },
    ]);
    await say(page, "Get a second opinion", "The second opinion agrees.");
    const nova = (await roster(page)).bots.find((bot) => bot.name === "Nova")!;
    expect(nova.threads).toHaveLength(1);
    const threadId = nova.threads[0]!;
    // The thread ran on the model asked for, and its answer came back to Nova's chat.
    expect(gateway.completions()[1]!.model).toBe("experiential-small");
    expect(toolResults(gateway).some((entry) => entry.includes("A second look: the plan holds."))).toBe(true);
    await sidebarOf(page).getByRole("button", { name: "Show threads of Nova" }).click();
    await expect(sidebarOf(page).getByRole("group", { name: "Threads of Nova" })).toContainText("Second opinion");

    // A folder, then the thread into it.
    gateway.script([
      { calls: [{ name: "chat_folders", arguments: { action: "create", name: "Research" } }] },
      { calls: [{ name: "chat_folders", arguments: { action: "move", folder_id: "Research", thread_id: threadId } }] },
      { text: "Filed it under Research." },
    ]);
    await say(page, "File it", "Filed it under Research.");
    const folder = page.locator(".crew-sb-folder-group").filter({ hasText: "Research" });
    await expect(folder).toContainText("Second opinion");
    expect((await roster(page)).bots.find((bot) => bot.id === nova.id)!.threadMeta[threadId]?.folder).toBeTruthy();

    // Close the thread from the main chat: it is marked done.
    gateway.script([{ calls: [{ name: "close_thread", arguments: { thread_id: threadId } }] }, { text: "Closed it." }]);
    await say(page, "Close that thread", "Closed it.");
    expect((await roster(page)).bots.find((bot) => bot.id === nova.id)!.threadMeta[threadId]?.done).toBe(true);
    expect(errors).toEqual([]);
  });
});

test("Crew team tools: a lead's change to a teammate's skill waits for review under Ask me first, and is refused under No", async () => {
  await withCrew(async ({ app, page, gateway, errors }) => {
    const orin = (await roster(page)).bots.find((bot) => bot.name === "Orin")!;
    await page.evaluate((id) => window.desktop.crew.invoke("skills", "create", `bot:${id}`, { name: "weekly-report", description: "Writes the weekly report.", instructions: "Gather the week's notes, then write the report." }), orin.id);

    // The setting, in Settings > Skills: Ask me first is the default.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const settings = page.getByRole("dialog", { name: "Settings", exact: true });
    const search = settings.getByRole("searchbox", { name: "Search settings" });
    const find = async () => {
      await search.fill("teammates' skills");
      await settings.getByRole("list", { name: "Search settings" }).getByRole("button").filter({ hasText: "A lead may change its teammates' skills" }).first().click();
    };
    await find();
    await expect(settings.getByRole("button", { name: "A lead may change its teammates' skills: Ask me first" })).toBeVisible();
    await page.keyboard.press("Escape");

    await anyRow(page, "Launch team").click();
    gateway.script([{ calls: [{ name: "skill_manage", arguments: { action: "disable", skill_name: "weekly-report", bot: "Orin" } }] }, { text: "Asked to turn it off." }]);
    await say(page, "Turn off Orin's weekly report", "Asked to turn it off.");
    await anyRow(page, "Orin").click();
    await openBotSettings(page, "Skills");
    await expect(page.locator("aside.crew-settings").getByRole("region", { name: "Skill proposals (1)" })).toBeVisible();

    // No: the lead is told it may not.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await find();
    await settings.getByRole("button", { name: "A lead may change its teammates' skills: Ask me first" }).click();
    await page.getByRole("menuitemcheckbox", { name: "No", exact: true }).or(page.getByRole("menuitem", { name: "No", exact: true })).click();
    await expect(settings.getByRole("button", { name: "A lead may change its teammates' skills: No" })).toBeVisible();
    await page.keyboard.press("Escape");
    await anyRow(page, "Launch team").click();
    gateway.script([{ calls: [{ name: "skill_manage", arguments: { action: "enable", skill_name: "weekly-report", bot: "Orin" } }] }, { text: "I may not." }]);
    await say(page, "Turn it back on", "I may not.");
    expect(toolResults(gateway).some((entry) => entry.includes("does not let a lead change its teammates' skills"))).toBe(true);
    expect(errors).toEqual([]);
  });
});

test("Crew team tools: a lead's create_bot copies another bot and the toast's Undo removes it", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    const orin = (await roster(page)).bots.find((bot) => bot.name === "Orin")!;
    await anyRow(page, "Launch team").click();
    gateway.script([{ calls: [{ name: "create_bot", arguments: { name: "Scout", copy_from_bot_id: "Orin" } }] }, { text: "Scout is here." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Make a second researcher");
    await input.press("Enter");
    // Making a bot is asked once per chat.
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow once" }).click();
    await expect(page.getByRole("main").getByText("Scout is here.")).toBeVisible({ timeout: 60_000 });
    await idle(page);
    const scout = (await roster(page)).bots.find((bot) => bot.name === "Scout")!;
    expect(scout).toMatchObject({ role: orin.role, personality: orin.personality, model: orin.model });
    const toast = page.getByRole("status").filter({ hasText: "Created Scout" });
    await expect(toast).toBeVisible();
    await toast.getByRole("button", { name: "Undo" }).click();
    await expect.poll(async () => (await roster(page)).bots.some((bot) => bot.name === "Scout")).toBe(false);
    await expect(anyRow(page, "Scout")).toHaveCount(0);
    expect(errors).toEqual([]);
  });
});

test("Crew team tools: a draft is edited in its card and moved to the message box, and a lead's team plan lists every change before it applies", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    await anyRow(page, "Wren").click();
    gateway.script([{ calls: [{ name: "show_draft", arguments: { title: "Reply to Dana", text: "Hi Dana, Thursday works." } }] }, { text: "Here is the draft." }]);
    await say(page, "Draft a reply to Dana", "Here is the draft.");
    const draft = page.getByRole("main").getByLabel("Reply to Dana", { exact: true });
    const box = draft.getByRole("textbox", { name: "Edit Reply to Dana" });
    await expect(box).toHaveValue("Hi Dana, Thursday works.");
    await box.fill("Hi Dana, Thursday at 3 works.");
    await draft.getByRole("button", { name: "Copy" }).click();
    await expect(draft.getByRole("button", { name: "Copied" })).toBeVisible();
    await draft.getByRole("button", { name: "Move to message box" }).click();
    await expect(page.getByRole("textbox", { name: "Message" })).toHaveValue(/Thursday at 3 works\./);
    await page.getByRole("textbox", { name: "Message" }).fill("");

    // The lead's plan: read before it applies, Applied after.
    await anyRow(page, "Launch team").click();
    gateway.script([{ calls: [{ name: "propose_team_setup", arguments: { reason: "You asked for an editor.", operations: [
      { op: "create", name: "Ivy", role: "Editor" }, { op: "update", bot: "Wren", role: "Senior writer" },
    ] } }] }, { text: "The team is set." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Add an editor and make Wren senior");
    await input.press("Enter");
    const plan = page.getByRole("main").getByLabel("Team plan", { exact: true });
    await expect(plan).toContainText("Waiting for you", { timeout: 30_000 });
    await expect(plan.getByRole("listitem")).toHaveText(["Make Ivy: role Editor", "Change Wren: role Senior writer"]);
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow once" }).click();
    await expect(page.getByRole("main").getByText("The team is set.")).toBeVisible({ timeout: 30_000 });
    await expect(plan).toContainText("Applied");
    expect((await roster(page)).bots.find((bot) => bot.name === "Wren")!.role).toBe("Senior writer");
    expect(errors).toEqual([]);
  });
});

test("Crew team tools: a bot's quiet mark shows under the message, and create_bot works in a project folder the person chose", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    await anyRow(page, "Launch team").click();
    gateway.script([{ calls: [{ name: "react", arguments: { mark: "agree" } }] }, { text: "" }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("We ship on Friday.");
    await input.press("Enter");
    const marks = page.getByRole("main").getByRole("list", { name: "Marks" });
    await expect(marks).toContainText("Nova: Agreed", { timeout: 30_000 });
    await idle(page);

    // A project folder the person gave Orin; the lead's new bot may work there, and nowhere else.
    const folder = await mkdtemp(join(tmpdir(), "exp-desktop-crew-cwd-"));
    try {
      await page.evaluate(async (path) => {
        const orin = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Orin")!;
        await window.desktop.crew.setFolder({ kind: "bot", id: orin.id }, { kind: "project", path });
      }, folder);
      gateway.script([{ calls: [{ name: "create_bot", arguments: { name: "Pax", role: "Site builder", cwd: "/etc" } }] },
        { calls: [{ name: "create_bot", arguments: { name: "Pax", role: "Site builder", cwd: folder } }] }, { text: "Pax works in the site folder." }]);
      await input.fill("Make a site builder in the site folder");
      await input.press("Enter");
      await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click();
      await expect(page.getByRole("main").getByText("Pax works in the site folder.")).toBeVisible({ timeout: 30_000 });
      await idle(page);
      const tools = gateway.completions().flatMap((request) => (request.messages as { role: string; content: unknown }[]).filter((entry) => entry.role === "tool").map((entry) => JSON.stringify(entry.content)));
      expect(tools.some((entry) => entry.includes("Use a folder the person already gave a bot or channel"))).toBe(true);
      const pax = (await roster(page)).bots.find((bot) => bot.name === "Pax")!;
      expect(pax.settings.folder).toEqual({ kind: "project", path: folder });
    } finally { await rm(folder, { recursive: true, force: true }); }
    expect(errors).toEqual([]);
  });
});
