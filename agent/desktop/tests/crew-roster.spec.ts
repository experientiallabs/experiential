import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, rosterPath, starterCrew } from "./crew-helpers.js";

const sidebarOf = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const row = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name, exact: true });
async function message(page: Page, text: string) {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}
async function menu(page: Page, bot: string, item: string) {
  await row(page, bot).click({ button: "right" });
  const list = page.getByRole("menu", { name: `${bot.replace(/, .*$/, "")} actions` });
  // The bot menu keeps eight items in three groups; the rest sit in its More submenu.
  if (["Rename…", "Duplicate", "Copy conversation ID", "Make Chief of Staff", "Hide from sidebar", "Archive", "Stop work"].includes(item)) await list.first().getByRole("menuitem", { name: "More", exact: true }).click();
  // Copy and export items sit together under More › Share and save.
  if (item === "Copy conversation ID") await list.getByRole("menuitem", { name: "Share and save", exact: true }).click();
  await list.getByRole("menuitem", { name: item, exact: true }).click();
}

test.describe.configure({ timeout: 180_000 });

test("Crew: bots run in parallel, a bot at its thread limit queues, and a paused bot holds its messages", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-roster-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    ({ app } = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    const page = await app.firstWindow();
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(page);
    await page.evaluate(async () => {
      const orin = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Orin")!;
      await window.desktop.crew.patchBot(orin.id, { settings: { threadLimit: 1 } });
    });
    gateway.script([{ text: "Nova is done.", delayMs: 5000 }, { text: "Orin is done.", delayMs: 5000 }, { text: "The thread is answered." }]);

    // Two bots, two sends back to back: both stream at the same time.
    await row(page, "Nova").click();
    await message(page, "First job");
    await row(page, "Orin").click();
    await message(page, "Second job");
    await expect(row(page, "Nova, working")).toBeVisible();
    await expect(row(page, "Orin, working")).toBeVisible();
    await expect.poll(async () => page.evaluate(async () => (await window.desktop.state()).active.length)).toBe(2);
    await page.screenshot({ path: testInfo.outputPath("parallel-light.png") });

    // A second thread of Orin, whose limit is one: the message waits for a free slot.
    await page.keyboard.press("ControlOrMeta+Shift+N");
    // The new thread opens before anything is typed, so the message is the thread's.
    await expect(page.locator("main > header")).toContainText("New conversation");
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    await message(page, "Third job");
    // The chat's queue list is the run scheduler's one queue, with why each message waits.
    const waiting = page.getByRole("region", { name: "Queued messages" });
    await expect(waiting).toContainText("Third job");
    await expect(waiting).toContainText(/waiting for a free slot/i);
    await page.screenshot({ path: testInfo.outputPath("queued-limit-light.png") });
    await expect(page.getByText("The thread is answered.")).toBeVisible({ timeout: 30_000 });
    await expect(waiting).toHaveCount(0);
    expect(gateway.completions().map((body) => JSON.stringify(body.messages).includes("Third job"))).toEqual([false, false, true]);

    // A paused bot: sends wait and nothing reaches the gateway until it is resumed.
    await menu(page, "Wren", "Pause bot");
    await row(page, "Wren, paused").click();
    const before = gateway.completions().length;
    gateway.script([{ text: "Wren is back." }]);
    await message(page, "Are you there?");
    await expect(waiting).toContainText("Are you there?");
    await expect(waiting).toContainText(/paused/i);
    await page.waitForTimeout(1500);
    expect(gateway.completions()).toHaveLength(before);
    await page.screenshot({ path: testInfo.outputPath("queued-paused-light.png") });
    // Pause is the one state the row says while messages wait for it.
    await expect(row(page, "Wren, paused")).toBeVisible();
    await menu(page, "Wren, paused", "Resume bot");
    await expect(page.getByText("Wren is back.")).toBeVisible({ timeout: 30_000 });
    expect(gateway.completions()).toHaveLength(before + 1);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew: the bot menu, undo after delete, reorder and pins survive a restart", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-roster-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    ({ app } = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    let page = await app.firstWindow();
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(page);
    gateway.script([{ text: "Wren here." }]);
    await row(page, "Wren").click();
    await message(page, "Hello Wren");
    await expect(page.getByText("Wren here.")).toBeVisible({ timeout: 30_000 });
    await row(page, "Nova").click();

    await row(page, "Wren").click({ button: "right" });
    await page.screenshot({ path: testInfo.outputPath("bot-menu-light.png") });
    await page.keyboard.press("Escape");

    await menu(page, "Wren", "Pin");
    await expect(sidebarOf(page).getByRole("button", { name: "Pinned: Wren" })).toBeVisible();
    await menu(page, "Wren", "Mark as unread");
    await expect(row(page, "Wren, new reply")).toBeVisible();
    await menu(page, "Wren, new reply", "Mark as read");
    await expect(row(page, "Wren")).toBeVisible();
    // The conversation ID is an Advanced mode item.
    await page.evaluate(() => localStorage.setItem("exp-code.settings.advanced", "on"));
    await menu(page, "Wren", "Copy conversation ID");
    const conversationId = await page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Wren")!.conversationId);
    expect(await app.evaluate(({ clipboard }) => clipboard.readText())).toBe(conversationId);
    await menu(page, "Wren", "Rename…");
    const rename = sidebarOf(page).getByRole("textbox", { name: "Rename Wren" });
    await rename.fill("Wren Ash");
    await rename.press("Enter");
    await expect(row(page, "Wren Ash")).toBeVisible();
    await menu(page, "Wren Ash", "Duplicate");
    await expect(row(page, "Wren Ash 2")).toBeVisible();
    await menu(page, "Wren Ash 2", "Hide from sidebar");
    await expect(row(page, "Wren Ash 2")).toHaveCount(0);
    await menu(page, "Wren Ash", "New thread");
    await expect(sidebarOf(page).getByRole("group", { name: "Threads of Wren Ash" })).toBeVisible();
    await menu(page, "Wren Ash", "View threads");
    await expect(page.getByRole("tab", { name: "Threads", selected: true })).toBeVisible();
    await menu(page, "Wren Ash", "Settings…");
    await expect(page.getByRole("region", { name: "Wren Ash settings" }).or(page.getByLabel("Wren Ash settings"))).toBeVisible();
    await page.getByRole("button", { name: "Wren Ash settings", exact: true }).click();
    // The whole crew's pause is the palette's (and the tray's), never one bot's menu.
    await expect(page.getByRole("menuitem", { name: "Pause every bot" })).toHaveCount(0);
    await page.keyboard.press("ControlOrMeta+K");
    await page.keyboard.type("Pause every bot");
    await page.keyboard.press("Enter");
    await expect(row(page, "Nova, paused")).toBeVisible();
    await page.keyboard.press("ControlOrMeta+K");
    await page.keyboard.type("Resume every bot");
    await page.keyboard.press("Enter");
    await expect(row(page, "Nova")).toBeVisible();
    await menu(page, "Wren Ash", "Archive");
    await expect(row(page, "Wren Ash")).toHaveCount(0);
    await sidebarOf(page).getByRole("button", { name: "New", exact: true }).click();
    await page.getByRole("menuitem", { name: /Archived bots/ }).click();
    const archived = page.getByRole("dialog", { name: "Archived bots" });
    await page.screenshot({ path: testInfo.outputPath("archived-light.png") });
    await archived.getByRole("button", { name: "Restore Wren Ash" }).click();
    await archived.getByRole("button", { name: "Close" }).click();
    await expect(row(page, "Wren Ash")).toBeVisible();

    // Delete shows an undo notice for six seconds; Undo brings the bot back with its conversations.
    await menu(page, "Wren Ash", "Delete…");
    const notice = page.getByRole("status").filter({ hasText: "Deleted Wren Ash" });
    await expect(notice).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("undo-delete-light.png") });
    await notice.getByRole("button", { name: "Undo" }).click();
    await row(page, "Wren Ash").click();
    await expect(page.getByText("Wren here.")).toBeVisible();
    expect(await page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Wren Ash")!.threads)).toHaveLength(1);
    // Without Undo the notice closes after six seconds and the bot is gone for good.
    await sidebarOf(page).getByRole("button", { name: "1 hidden bot" }).click();
    await menu(page, "Wren Ash 2", "Delete…");
    await page.waitForTimeout(6500);
    expect(await page.evaluate(async () => (await window.desktop.crew.roster()).bots.map((bot) => bot.name))).not.toContain("Wren Ash 2");

    // Drag Wren above Nova: the order persists across a restart, and so does the pin.
    await row(page, "Wren Ash").dragTo(row(page, "Nova"), { targetPosition: { x: 20, y: 4 } });
    const order = () => page.evaluate(async () => (await window.desktop.crew.roster()).bots.map((bot) => bot.name));
    await expect.poll(order).toEqual(["Wren Ash", "Nova", "Orin"]);
    await row(page, "Orin").focus();
    await page.keyboard.press("Alt+ArrowUp");
    await expect.poll(order).toEqual(["Wren Ash", "Orin", "Nova"]);
    expect(errors).toEqual([]);
    await app.close(); app = undefined;
    ({ app } = await launchCrew(root, gateway, (next) => expect(row(next, "Nova")).toBeVisible()));
    page = await app.firstWindow();
    expect(await order()).toEqual(["Wren Ash", "Orin", "Nova"]);
    await expect(sidebarOf(page).getByRole("button", { name: "Pinned: Wren Ash" })).toBeVisible();
    const names = await sidebarOf(page).getByRole("button").evaluateAll((buttons) => buttons.map((button) => button.getAttribute("aria-label") ?? "").filter((name) => ["Wren Ash", "Orin", "Nova"].includes(name)));
    expect(names).toEqual(["Wren Ash", "Orin", "Nova"]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew: a bot's model and effort reach the request, and a backup model answers when the model is down", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-roster-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    ({ app } = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    const page = await app.firstWindow();
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(page);
    await row(page, "Nova").click();
    await page.getByRole("button", { name: "Settings", exact: true }).click();
    const settings = page.getByLabel("Nova settings");
    await expect(settings).toBeVisible();
    await settings.getByRole("button", { name: /^Model/ }).first().click();
    await settings.getByRole("button", { name: /^Choose model/ }).first().click();
    await page.getByRole("dialog", { name: "Choose a model" }).getByRole("option", { name: /experiential-small/ }).click();
    await settings.getByRole("radiogroup", { name: "Reasoning effort" }).getByRole("radio", { name: "High" }).click();
    await settings.getByRole("button", { name: "Add backup model" }).click();
    await page.getByRole("dialog", { name: "Choose a model" }).getByRole("option", { name: /experiential-large/ }).click();
    await expect(settings.getByRole("list", { name: "Backup models" })).toBeVisible();
    await expect(settings.getByText("Saved").first()).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("settings-model-light.png") });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("settings-model-dark.png") });
    await page.emulateMedia({ colorScheme: "light" });

    gateway.script([{ status: 503, error: "upstream overloaded" }, { text: "Answered by the backup." }]);
    await message(page, "Which model are you?");
    await expect(page.getByText("Answered by the backup.")).toBeVisible({ timeout: 30_000 });
    const [first, second] = gateway.completions().slice(-2);
    expect(first).toMatchObject({ model: "experiential-small", reasoning_effort: "high" });
    expect(second).toMatchObject({ model: "experiential-large", reasoning_effort: "high" });
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew: a version 1 roster opens with its bots, teams and conversations", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-roster-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    ({ app } = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    let page = await app.firstWindow();
    await starterCrew(page);
    gateway.script([{ text: "Hello from the old days." }]);
    await row(page, "Nova").click();
    await message(page, "Remember me");
    await expect(page.getByText("Hello from the old days.")).toBeVisible({ timeout: 30_000 });
    await app.close(); app = undefined;
    // Rewrite the roster as the first release saved it: bots and teams, nothing else.
    const path = await rosterPath(root);
    const current = JSON.parse(await readFile(path, "utf8")) as { bots: Record<string, unknown>[]; channels: Record<string, unknown>[] };
    const keep = <T extends Record<string, unknown>>(record: T, keys: string[]) => Object.fromEntries(keys.map((key) => [key, record[key]]));
    await writeFile(path, JSON.stringify({
      bots: current.bots.map((bot) => keep(bot, ["id", "name", "role", "personality", "model", "color", "conversationId", "createdAt"])),
      teams: current.channels.map((channel) => keep(channel, ["id", "name", "leadId", "memberIds", "conversationId", "createdAt"])),
    }));
    ({ app } = await launchCrew(root, gateway, (next) => expect(row(next, "Launch team")).toBeVisible()));
    page = await app.firstWindow();
    for (const name of ["Nova", "Orin", "Wren"]) await expect(row(page, name)).toBeVisible();
    await row(page, "Nova").click();
    await expect(page.getByText("Hello from the old days.")).toBeVisible();
    expect(JSON.parse(await readFile(path, "utf8")).version).toBe(5);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew: the command palette finds bots and conversations, and every listed shortcut works", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-roster-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    ({ app } = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    const page = await app.firstWindow();
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(page);
    // A thread with Nova whose title is its first message.
    await row(page, "Nova").click();
    await page.keyboard.press("ControlOrMeta+Shift+N");
    // The new thread opens before anything is typed, so the message is the thread's.
    await expect(page.locator("main > header")).toContainText("New conversation");
    gateway.script([{ text: "Filed." }]);
    await message(page, "Quarterly taxes checklist");
    await expect(page.getByText("Filed.")).toBeVisible({ timeout: 30_000 });
    await row(page, "Orin").click();

    const palette = page.getByRole("dialog", { name: "Command palette" });
    const search = palette.getByRole("combobox", { name: "Search bots, conversations and commands" });
    await page.keyboard.press("ControlOrMeta+K");
    await expect(palette).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("palette-light.png") });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("palette-dark.png") });
    await page.emulateMedia({ colorScheme: "light" });
    await search.fill("wren");
    await expect(palette.getByRole("option", { name: /Wren/ }).first()).toBeVisible();
    await search.press("Enter");
    await expect(palette).toHaveCount(0);
    await expect(page.getByRole("heading", { name: "Say hi to Wren" })).toBeVisible();
    await page.keyboard.press("ControlOrMeta+K");
    await search.fill("taxes");
    await palette.getByRole("option", { name: /Quarterly taxes checklist/ }).click();
    await expect(page.getByText("Filed.")).toBeVisible();

    // The sheet lists every shortcut of the registry; each one is exercised below.
    await page.keyboard.press("ControlOrMeta+/");
    const sheet = page.getByRole("dialog", { name: "Keyboard shortcuts" });
    await expect(sheet).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("shortcuts-light.png") });
    const listed = await sheet.locator("[data-shortcut]").evaluateAll((rows) => rows.map((entry) => entry.getAttribute("data-shortcut")));
    await page.keyboard.press("Escape");
    await expect(sheet).toHaveCount(0);
    const checks: Record<string, () => Promise<void>> = {
      palette: async () => { await page.keyboard.press("ControlOrMeta+K"); await expect(palette).toBeVisible(); await page.keyboard.press("Escape"); await expect(palette).toHaveCount(0); },
      shortcuts: async () => {
        await page.keyboard.press("ControlOrMeta+/"); await expect(sheet).toBeVisible(); await page.keyboard.press("Escape");
        // "?" opens the sheet when nothing takes typing: leave whatever field has focus first (a heading
        // click can land on the bot panel's in-place name editor, where "?" is a character).
        await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
        await page.locator("body").press("?"); await expect(sheet).toBeVisible(); await page.keyboard.press("Escape");
      },
      jump: async () => { await row(page, "Wren").click(); await page.keyboard.press("ControlOrMeta+2"); await expect(page.getByRole("heading", { name: "Say hi to Orin" })).toBeVisible(); },
      "next-chat": async () => {
        await row(page, "Orin").click();
        await page.keyboard.press("ControlOrMeta+Shift+BracketRight");
        await expect(page.getByRole("heading", { name: "Say hi to Wren" })).toBeVisible();
      },
      "previous-chat": async () => {
        await row(page, "Launch team").click();
        await page.keyboard.press("ControlOrMeta+Shift+BracketLeft"); await expect(page.getByRole("heading", { name: "Say hi to Wren" })).toBeVisible();
      },
      // Ctrl+Tab steps the open bot's own threads (crew-navigation.spec.ts covers them in full).
      "next-thread": async () => {
        await row(page, "Wren").click();
        await page.keyboard.press("Control+Tab"); await expect(page.getByRole("heading", { name: "Say hi to Wren" })).toBeVisible();
      },
      "previous-thread": async () => {
        await row(page, "Wren").click();
        await page.keyboard.press("Control+Shift+Tab"); await expect(page.getByRole("heading", { name: "Say hi to Wren" })).toBeVisible();
      },
      "history-back": async () => {
        await row(page, "Orin").click(); await row(page, "Wren").click();
        await page.keyboard.press("ControlOrMeta+BracketLeft"); await expect(page.getByRole("heading", { name: "Say hi to Orin" })).toBeVisible();
      },
      "history-forward": async () => {
        await row(page, "Orin").click(); await row(page, "Wren").click();
        await page.keyboard.press("ControlOrMeta+BracketLeft"); await expect(page.getByRole("heading", { name: "Say hi to Orin" })).toBeVisible();
        await page.keyboard.press("ControlOrMeta+BracketRight"); await expect(page.getByRole("heading", { name: "Say hi to Wren" })).toBeVisible();
      },
      // Without a call the call keys leave the window as it is (crew-navigation.spec.ts presses them in a call).
      "call-mute": async () => { await page.keyboard.press("ControlOrMeta+Shift+M"); await expect(page.getByRole("region", { name: /^Call with / })).toHaveCount(0); },
      "call-hang-up": async () => { await page.keyboard.press("ControlOrMeta+Shift+H"); await expect(page.getByRole("region", { name: /^Call with / })).toHaveCount(0); },
      "edit-last": async () => {
        await row(page, "Nova").click();
        await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0, { timeout: 20_000 });
        gateway.script([{ text: "Noted the edit test." }]);
        await message(page, "Edit me later");
        await expect(page.getByText("Noted the edit test.")).toBeVisible({ timeout: 30_000 });
        await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0, { timeout: 20_000 });
        const input = page.getByRole("textbox", { name: "Message" });
        await input.fill(""); await input.press("ArrowUp");
        await expect(page.getByRole("textbox", { name: "Edit message" })).toBeVisible();
        await page.getByRole("textbox", { name: "Edit message" }).press("Escape");
      },
      "send-follow-up": async () => {
        await row(page, "Orin").click();
        gateway.script([{ text: "Slow one.", delayMs: 3_000 }, { text: "Follow-up answered." }]);
        await message(page, "Start slowly");
        await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
        const input = page.getByRole("textbox", { name: "Message" });
        await input.fill("And after that"); await input.press("ControlOrMeta+Enter");
        await expect(page.locator("section.crew-queue")).toContainText("And after that");
        await expect(page.getByText("Follow-up answered.")).toBeVisible({ timeout: 30_000 });
      },
      dictation: async () => {
        // Mod+D starts dictation in the message box; the press needs a microphone, so only its listing is checked here (crew-voice.spec.ts records).
        await expect(page.getByRole("textbox", { name: "Message" })).toBeVisible();
      },
      "next-attention": async () => {
        await row(page, "Orin").click();
        await menu(page, "Wren", "Mark as unread");
        await expect(row(page, "Wren, new reply")).toBeVisible();
        await page.locator("main > header").click({ position: { x: 400, y: 20 } });
        await page.keyboard.press("Alt+ArrowDown"); await expect(page.locator("main > header")).toContainText("Wren");
      },
      "previous-attention": async () => {
        await row(page, "Orin").click();
        await menu(page, "Nova", "Mark as unread");
        await page.locator("main > header").click({ position: { x: 400, y: 20 } });
        await page.keyboard.press("Alt+ArrowUp");
        await expect(page.locator("main > header")).toContainText("Nova");
      },
      "new-bot": async () => {
        await page.keyboard.press("ControlOrMeta+N"); await expect(page.getByRole("dialog", { name: "New bot" })).toBeVisible();
        await page.keyboard.press("Escape");
        await expect(page.getByRole("dialog", { name: "New bot" })).toHaveCount(0);
      },
      "new-thread": async () => {
        await row(page, "Nova").click();
        const before = await page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!.threads.length);
        await page.keyboard.press("ControlOrMeta+Shift+N");
        await expect.poll(() => page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!.threads.length)).toBe(before + 1);
      },
      "bot-settings": async () => { await row(page, "Nova").click(); await page.keyboard.press("ControlOrMeta+Shift+E"); await expect(page.getByLabel("Nova settings")).toBeVisible(); await page.getByRole("button", { name: "Nova settings", exact: true }).click(); },
      "pause-bot": async () => {
        await row(page, "Nova").click();
        await page.keyboard.press("ControlOrMeta+Shift+P"); await expect(row(page, "Nova, paused")).toBeVisible();
        await page.keyboard.press("ControlOrMeta+Shift+P"); await expect(row(page, "Nova")).toBeVisible();
      },
      stop: async () => {
        await row(page, "Nova").click();
        gateway.script([{ text: "Too slow.", delayMs: 20_000 }]);
        await message(page, "Take your time");
        await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
        await page.keyboard.press("ControlOrMeta+.");
        await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0, { timeout: 20_000 });
      },
      // A click on the chat's own heading moves focus off the message box (the sidebar's headings fold their sections).
      "focus-composer": async () => { await page.getByRole("main").getByRole("heading").first().click().catch(() => {}); await page.keyboard.press("ControlOrMeta+L"); await expect(page.getByRole("textbox", { name: "Message" })).toBeFocused(); },
      send: async () => {
        await row(page, "Nova").click();
        gateway.script([{ text: "Sent with Return." }]);
        await page.getByRole("textbox", { name: "Message" }).fill("Return sends"); await page.keyboard.press("Enter");
        await expect(page.getByText("Sent with Return.")).toBeVisible({ timeout: 30_000 });
      },
      "new-line": async () => {
        const input = page.getByRole("textbox", { name: "Message" });
        await input.fill("one"); await input.press("Shift+Enter"); await input.pressSequentially("two");
        await expect(input).toHaveValue("one\ntwo"); await input.fill("");
      },
      "toggle-sidebar": async () => {
        // Mod+\\ turns the sidebar into its icon column and back (the header's toggle hides it).
        await page.keyboard.press("ControlOrMeta+Backslash"); await expect(page.locator("aside.sidebar[data-icons]")).toBeVisible();
        await page.keyboard.press("ControlOrMeta+Backslash"); await expect(page.locator("aside.sidebar[data-icons]")).toHaveCount(0);
        await expect(sidebarOf(page)).toBeVisible();
      },
      settings: async () => {
        // Cmd/Ctrl+, is the application menu's accelerator; key presses in the page never reach native menus.
        const accelerator = await app!.evaluate(({ Menu }) => { const item = Menu.getApplicationMenu()?.getMenuItemById("settings"); item?.click(); return item?.accelerator; });
        expect(accelerator).toBe("CmdOrCtrl+,");
        await expect(page.getByRole("dialog", { name: /Settings/ })).toBeVisible(); await page.keyboard.press("Escape");
      },
      find: async () => {
        // The chat's own find bar, and only one.
        await row(page, "Nova").click();
        await page.keyboard.press("ControlOrMeta+F");
        const find = page.getByRole("search", { name: "Find in this conversation" });
        await expect(find).toHaveCount(1);
        await expect(find.getByRole("textbox")).toBeFocused();
        await page.keyboard.press("Escape");
        await expect(find).toHaveCount(0);
      },
      "start-fresh": async () => {
        await row(page, "Nova").click();
        gateway.script([{ text: "Tea noted." }]);
        await message(page, "I like tea");
        await expect(page.getByText("Tea noted.")).toBeVisible({ timeout: 30_000 });
        await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0, { timeout: 20_000 });
        await page.keyboard.press("ControlOrMeta+Shift+K");
        // The next turn starts fresh, below a divider.
        gateway.script([{ text: "Hello again." }]);
        await message(page, "Hello");
        await expect(page.getByRole("separator").filter({ hasText: "Fresh start" })).toBeVisible({ timeout: 30_000 });
        expect(JSON.stringify(gateway.completions().at(-1)!.messages)).not.toContain("I like tea");
      },
      "new-channel": async () => {
        await page.keyboard.press("ControlOrMeta+Alt+N"); await expect(page.getByRole("dialog", { name: "New channel" })).toBeVisible();
        await page.keyboard.press("Escape");
        await expect(page.getByRole("dialog", { name: "New channel" })).toHaveCount(0);
      },
      inbox: async () => {
        await page.keyboard.press("ControlOrMeta+Shift+I");
        await expect(page.getByRole("complementary", { name: "Inbox" })).toBeVisible();
        await page.keyboard.press("ControlOrMeta+Shift+I");
        await expect(page.getByRole("complementary", { name: "Inbox" })).toHaveCount(0);
      },
      close: async () => { await page.keyboard.press("ControlOrMeta+K"); await page.keyboard.press("Escape"); await expect(palette).toHaveCount(0); },
    };
    expect(listed.sort()).toEqual(Object.keys(checks).sort());
    for (const id of listed) await test.step(`shortcut ${id}`, checks[id!]!);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
