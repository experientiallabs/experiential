import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import type { CrewChat } from "../src/shared.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";
import { openProfileTab } from "./crew-profile-tabs.js";

/**
 * A bot's threads in the sidebar and its Threads tab: rename by double-click, pin (first, and in the
 * Inbox), copy a link that opens the thread, the six-row cap, tree keys with Delete and Undo, read
 * marks per thread, last lines, Working and Recent groups, Regenerate title and deleting archived threads.
 */
test.describe.configure({ timeout: 240_000 });

const sidebarOf = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const anyRow = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name: new RegExp(`^${name}(,|$)`) }).first();
const threadsOf = (page: Page, bot: string) => sidebarOf(page).getByRole("group", { name: new RegExp(`${bot}`) });
const threadRow = (page: Page, bot: string, title: string) => threadsOf(page, bot).getByRole("button", { name: new RegExp(`^${title}(,|$)`) }).first();
const idle = (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 60_000 }).toBe(0);
const openLink = (app: ElectronApplication, url: string) => app.evaluate(({ app: electronApp }, link) => electronApp.emit("open-url", { preventDefault() {} }, link), url);

async function withCrew(body: (context: { app: ElectronApplication; page: Page; gateway: FakeGateway; errors: string[] }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-threads-rows-"));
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

/** Threads for a bot (setup through the host), titled in order. */
async function threads(page: Page, bot: string, titles: string[]): Promise<CrewChat[]> {
  return page.evaluate(async ({ bot, titles }) => {
    const id = (await window.desktop.crew.roster()).bots.find((entry) => entry.name === bot)!.id;
    const made = [];
    for (const title of titles) { const chat = await window.desktop.crew.newThread(id); await window.desktop.crew.renameThread(chat, title); made.push(chat); }
    return made;
  }, { bot, titles });
}
async function expand(page: Page, bot: string) {
  // The chevron says Show threads while folded and Hide threads while open.
  const show = sidebarOf(page).getByRole("button", { name: `Show threads of ${bot}` });
  await expect(show.or(sidebarOf(page).getByRole("button", { name: `Hide threads of ${bot}` }))).toBeVisible();
  if (await show.count()) await show.click();
}

test("Crew thread rows: double-click rename, pin first and in the Inbox, and a copied link opens the thread", async () => {
  await withCrew(async ({ app, page, errors }) => {
    await threads(page, "Nova", ["Thread 1", "Thread 2", "Thread 3"]);
    await expand(page, "Nova");
    await threadRow(page, "Nova", "Thread 1").dblclick();
    const field = page.getByRole("textbox", { name: "Rename Thread 1" });
    await field.fill("Renamed");
    await field.press("Enter");
    await expect(threadRow(page, "Nova", "Renamed")).toBeVisible();

    // Pin Thread 3: it leads Nova's threads (after Main), says it is pinned, and shows in the Inbox.
    await threadRow(page, "Nova", "Thread 3").click({ button: "right" });
    await page.getByRole("menuitem", { name: "Pin thread", exact: true }).click();
    const firstThread = threadsOf(page, "Nova").locator(".crew-sb-thread-button:not([aria-label^='Main thread'])").first();
    await expect(firstThread).toHaveAccessibleName(/^Thread 3, pinned/);
    await sidebarOf(page).getByRole("button", { name: /^Inbox/ }).click();
    await expect(page.getByRole("region", { name: "Pinned threads" })).toContainText("Thread 3");
    await sidebarOf(page).getByRole("button", { name: /^Inbox/ }).click();
    await page.reload();
    await expand(page, "Nova");
    await expect(threadsOf(page, "Nova").locator(".crew-sb-thread-button:not([aria-label^='Main thread'])").first()).toHaveAccessibleName(/^Thread 3, pinned/);

    // Copy link: the link opens that thread through the open-link path.
    await threadRow(page, "Nova", "Thread 2").click({ button: "right" });
    await page.getByRole("menuitem", { name: "Copy link", exact: true }).click();
    await expect.poll(() => app.evaluate(({ clipboard }) => clipboard.readText())).toMatch(/^exp-crew:\/\/thread\//);
    const link = await app.evaluate(({ clipboard }) => clipboard.readText());
    await anyRow(page, "Orin").click();
    await openLink(app, link);
    await expect(threadRow(page, "Nova", "Thread 2")).toHaveAttribute("aria-current", "page");
    expect(errors).toEqual([]);
  });
});

test("Crew thread rows: six rows then Show all, tree keys with Delete and Undo, and Mark all conversations as read", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    const made = await threads(page, "Nova", ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]);
    await expand(page, "Nova");
    await expect(threadsOf(page, "Nova").locator(".crew-sb-thread-button")).toHaveCount(6);
    await threadsOf(page, "Nova").getByRole("button", { name: "Show all 8 threads" }).click();
    await expect(threadsOf(page, "Nova").locator(".crew-sb-thread-button")).toHaveCount(8);

    // Tree keys: Down moves focus to the next row; Delete archives the focused thread, with Undo.
    await threadRow(page, "Nova", "T1").focus();
    await page.keyboard.press("ArrowDown");
    await expect(threadRow(page, "Nova", "T2")).toBeFocused();
    await page.keyboard.press("Delete");
    const toast = page.getByRole("status").filter({ hasText: "Archived T2" });
    await expect(toast).toBeVisible();
    await expect(threadRow(page, "Nova", "T2")).toHaveCount(0);
    await toast.getByRole("button", { name: "Undo" }).click();
    await expect(threadRow(page, "Nova", "T2")).toBeVisible();

    // Replies in two threads while the person is elsewhere: each thread has its own unread mark.
    await anyRow(page, "Orin").click();
    gateway.script([{ text: "Reply one." }, { text: "Reply two." }]);
    await page.evaluate(async ([a, b]: CrewChat[]) => { await window.desktop.crew.send(a!, "one"); await window.desktop.crew.send(b!, "two"); }, [made[2]!, made[3]!]);
    await idle(page);
    await expect(threadRow(page, "Nova", "T3")).toHaveAccessibleName(/new reply/);
    await expect(threadRow(page, "Nova", "T4")).toHaveAccessibleName(/new reply/);
    await anyRow(page, "Nova").click({ button: "right" });
    await page.getByRole("menuitem", { name: "Mark all conversations as read", exact: true }).click();
    await expect(threadRow(page, "Nova", "T3")).not.toHaveAccessibleName(/new reply/);
    await expect(threadRow(page, "Nova", "T4")).not.toHaveAccessibleName(/new reply/);
    expect(errors).toEqual([]);
  });
});

test("Crew Threads tab: last lines, Working and Recent groups, Regenerate title, and deleting archived threads", async () => {
  await withCrew(async ({ app, page, gateway, errors }) => {
    const [alpha, busy, old1, old2] = (await threads(page, "Nova", ["Alpha", "Busy", "Old one", "Old two"])) as [CrewChat, CrewChat, CrewChat, CrewChat];
    gateway.script([{ text: "Alpha line." }]);
    await page.evaluate((chat) => window.desktop.crew.send(chat, "hello"), alpha);
    await idle(page);
    await anyRow(page, "Nova").click();
    // Activity's Threads card: three rows, a search that finds one, and New thread.
    await openProfileTab(page, "Activity");
    const card = page.getByRole("tabpanel").getByRole("region", { name: "Threads" });
    await expect(card.getByRole("listitem")).toHaveCount(3);
    await card.getByRole("searchbox", { name: "Search Nova's threads" }).fill("alp");
    await expect(card.getByRole("listitem")).toHaveCount(1);
    await expect(card).toContainText("Alpha");
    await card.getByRole("searchbox", { name: "Search Nova's threads" }).fill("");
    await card.getByRole("button", { name: "New thread", exact: true }).click();
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.roster())).bots.find((bot) => bot.name === "Nova")!.threads.length).toBe(5);
    await anyRow(page, "Nova").click();
    await openProfileTab(page, "Threads");
    const panel = page.getByRole("tabpanel");
    await expect(panel.getByRole("button", { name: /^Alpha/ }).locator(".crew-bp-row-line")).toHaveAttribute("data-line", "Alpha line.");
    await expect(panel.getByRole("button", { name: /^Alpha/ })).toHaveAccessibleDescription("Alpha line.");

    // A running thread sits under Working.
    gateway.script([{ text: "Slow.", delayMs: 6_000 }]);
    await page.evaluate((chat) => window.desktop.crew.send(chat, "work"), busy);
    await expect(panel.getByRole("region", { name: "Working · 1" })).toContainText("Busy", { timeout: 15_000 });
    await idle(page);
    await expect(panel.getByRole("region", { name: /^Recent ·/ })).toContainText("Busy");

    // Regenerate title asks the model for a title and renames the thread.
    gateway.script([{ text: "Greeting Notes" }]);
    await panel.getByRole("button", { name: "More for Alpha" }).click();
    await page.getByRole("menuitem", { name: "Regenerate title", exact: true }).click();
    await expect(panel.getByRole("button", { name: /^Greeting Notes/ })).toBeVisible({ timeout: 15_000 });

    // Two archived threads: the bot menu deletes both after the host's confirmation.
    await page.evaluate(async ([a, b]: CrewChat[]) => { await window.desktop.crew.archiveThread(a!, true); await window.desktop.crew.archiveThread(b!, true); }, [old1, old2]);
    await app.evaluate(({ dialog }) => { dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as never; });
    await anyRow(page, "Nova").click({ button: "right" });
    await page.getByRole("menuitem", { name: "Delete archived threads (2)…", exact: true }).click();
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.roster())).bots.find((bot) => bot.name === "Nova")!.threads.length).toBe(3);
    expect(errors).toEqual([]);
  });
});
