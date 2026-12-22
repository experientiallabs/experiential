import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { box, idle, MODELS, say, withCrew } from "./crew-chat-helpers.js";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const pill = (page: Page) => page.getByRole("button", { name: "Nova menu", exact: true });
const headerMenu = (page: Page) => page.getByRole("menu", { name: "Nova menu", exact: true });
const threadsOfNova = (page: Page) => page.getByRole("group", { name: /Nova/ }).first();
const header = (page: Page) => page.locator("main > header");

/** What Nova's main conversation is called in the thread list and tabs: its title (from its first message), else Nova. */
async function mainTitle(page: Page): Promise<string> {
  return page.evaluate(async () => {
    const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
    const title = (await window.desktop.state()).conversations.find((entry) => entry.id === nova.conversationId)?.title?.trim();
    return title && title !== "New conversation" ? title : nova.name;
  });
}

/** A new thread of Nova with one exchange, titled by its first message. */
async function newThread(page: Page, gateway: FakeGateway, text: string) {
  await page.keyboard.press("ControlOrMeta+Shift+N");
  await expect(header(page)).toContainText("New conversation");
  gateway.script([{ text: `Reply to ${text}.` }]);
  await say(page, text);
  await expect(page.getByText(`Reply to ${text}.`)).toBeVisible({ timeout: 30_000 });
  await idle(page);
}

/** Answers the app's native confirm with Cancel or the action, and returns the message it asked. */
async function answerConfirm(app: ElectronApplication, confirm: boolean): Promise<() => Promise<string>> {
  await app.evaluate(({ dialog }, yes) => {
    const asked: string[] = [];
    (globalThis as { askedConfirms?: string[] }).askedConfirms = asked;
    dialog.showMessageBox = (async (...args: unknown[]) => {
      const options = args.find((arg) => typeof arg === "object" && arg !== null && "message" in (arg as object)) as { message: string };
      asked.push(options.message);
      return { response: yes ? 1 : 0, checkboxChecked: false };
    }) as typeof dialog.showMessageBox;
  }, confirm);
  return () => app.evaluate(() => ((globalThis as { askedConfirms?: string[] }).askedConfirms ?? []).join("\n"));
}

test("Crew chat header: the thread list, Back to main, Pin thread and Mark done", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway) => {
    gateway.script([{ text: "Hello from the main chat." }]);
    await say(page, "hello");
    await expect(page.getByText("Hello from the main chat.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await newThread(page, gateway, "first job");

    // The header menu lists the main conversation (by its title, never a bare "Main") and the thread (the open one checked).
    await pill(page).click();
    await expect(headerMenu(page).getByRole("menuitemcheckbox", { name: "first job" })).toHaveAttribute("aria-checked", "true");
    await headerMenu(page).getByRole("menuitemcheckbox", { name: await mainTitle(page), exact: true }).click();
    await expect(page.getByText("Hello from the main chat.")).toBeVisible();
    await expect(page.getByRole("button", { name: "Back to main" })).toHaveCount(0);

    // Back in the thread: Back to main opens the main conversation.
    await pill(page).click();
    await headerMenu(page).getByRole("menuitemcheckbox", { name: "first job" }).click();
    await expect(page.getByText("Reply to first job.")).toBeVisible();
    await page.getByRole("button", { name: "Back to main" }).click();
    await expect(page.getByText("Hello from the main chat.")).toBeVisible();

    // Pin thread from the header: the sidebar row is pinned and the menu now offers Unpin thread.
    await pill(page).click();
    await headerMenu(page).getByRole("menuitemcheckbox", { name: "first job" }).click();
    await pill(page).click();
    await headerMenu(page).getByRole("menuitem", { name: "Pin thread" }).click();
    await expect(threadsOfNova(page).getByRole("button", { name: /^first job, pinned/ })).toBeVisible();
    await pill(page).click();
    await expect(headerMenu(page).getByRole("menuitem", { name: "Unpin thread" })).toBeVisible();

    // Mark done: the thread leaves the open list and the main conversation opens.
    await headerMenu(page).getByRole("menuitem", { name: "Mark done" }).click();
    await expect(page.getByText("Hello from the main chat.")).toBeVisible();
    await expect(threadsOfNova(page).getByRole("button", { name: /^first job/ })).toHaveCount(0);
    await pill(page).click();
    await expect(headerMenu(page).getByRole("menuitemcheckbox", { name: "first job" })).toHaveCount(0);
    // About Nova opens the bot's panel.
    await headerMenu(page).getByRole("menuitem", { name: "About Nova" }).click();
    await expect(page.getByRole("tab", { name: "Activity", exact: true })).toHaveAttribute("aria-selected", "true");
  });
});

test("Crew chat commands: /archive and /delete act on the open thread", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway, app) => {
    await newThread(page, gateway, "to archive");
    await box(page).fill("/archive");
    await expect(page.getByRole("option", { name: /archive/ }).first()).toBeVisible();
    await box(page).press("Enter");
    await expect(page.getByText("Conversation archived")).toBeVisible();
    await expect(header(page)).not.toContainText("to archive");
    await expect(threadsOfNova(page).getByRole("button", { name: /^to archive/ })).toHaveCount(0);

    // /delete asks first, naming the thread: Cancel keeps it, Delete removes it.
    await newThread(page, gateway, "to delete");
    const asked = await answerConfirm(app, false);
    await box(page).fill("/delete");
    await box(page).press("Enter");
    await expect.poll(asked).toContain("to delete");
    await expect(header(page)).toContainText("to delete");
    await answerConfirm(app, true);
    await box(page).fill("/delete");
    await box(page).press("Enter");
    await expect(page.getByText("Conversation deleted")).toBeVisible();
    await expect(threadsOfNova(page).getByRole("button", { name: /^to delete/ })).toHaveCount(0);

    // The main conversation offers neither command.
    await box(page).fill("/");
    await expect(page.getByRole("option", { name: /^\/archive/ })).toHaveCount(0);
    await expect(page.getByRole("option", { name: /^\/delete/ })).toHaveCount(0);
  });
});

test("Crew chat header and approvals for a new profile (staged surfaces on): threads and Allow for this request are reachable", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-threads-new-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const saved = await holdTestCredentials(root);
    app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
      PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_DISCOVERY: "on" } });
    await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    const page = await app.firstWindow();
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await page.evaluate(async () => { await window.desktop.crew.saveBot(null, { name: "Nova", role: "Planner", personality: "", model: "experiential-large", color: "green" }); });
    await page.reload();
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();

    gateway.script([{ calls: [{ name: "bash", arguments: { command: "echo one" } }] }, { calls: [{ name: "bash", arguments: { command: "echo two" } }] }, { text: "Both ran." }]);
    await say(page, "Run both");
    const review = page.getByRole("region", { name: "Tool approval" });
    await review.getByRole("button", { name: "More ways to allow" }).click();
    await page.getByRole("menuitem", { name: "Allow for this request" }).click();
    await expect(page.getByText("Both ran.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("list", { name: "Answered approvals" })).toContainText("Approved for this request");
    await idle(page);

    await pill(page).click();
    await headerMenu(page).getByRole("menuitem", { name: "New thread" }).click();
    await expect(header(page)).toContainText("New conversation");
    await expect(page.getByText("Both ran.")).toHaveCount(0);
    gateway.script([{ text: "Thread reply." }]);
    await say(page, "side job");
    await expect(page.getByText("Thread reply.")).toBeVisible({ timeout: 30_000 });
    await page.getByRole("button", { name: "Back to main" }).click();
    await expect(page.getByText("Both ran.")).toBeVisible();
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew chat header: thread tabs (Settings, Chat) and the tag that says where the chat works", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway, app) => {
    // The pill says the conversation works in the bot's private folder.
    await expect(pill(page)).toContainText("Private");
    await expect(page.locator(".crew-head-tag")).toHaveAttribute("title", "Works in its own private folder");
    gateway.script([{ text: "Main reply." }]);
    await say(page, "hello");
    await expect(page.getByText("Main reply.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await newThread(page, gateway, "tab job");
    // Off by default: no tabs.
    await expect(page.getByRole("tablist", { name: "Threads of Nova" })).toHaveCount(0);

    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const dialog = page.getByRole("dialog", { name: "Settings", exact: true });
    await dialog.getByRole("tab", { name: "Chat", exact: true }).click();
    await dialog.getByRole("switch", { name: "Thread tabs" }).check();
    await page.keyboard.press("Escape");

    const tabs = page.getByRole("tablist", { name: "Threads of Nova" });
    await expect(tabs.getByRole("tab", { name: "tab job" })).toHaveAttribute("aria-selected", "true");
    // The main conversation's tab carries its title, never a bare "Main".
    const main = await mainTitle(page);
    await tabs.getByRole("tab", { name: main, exact: true }).click();
    await expect(page.getByText("Main reply.")).toBeVisible();
    await expect(tabs.getByRole("tab", { name: main, exact: true })).toHaveAttribute("aria-selected", "true");
    await tabs.getByRole("tab", { name: "tab job" }).click();
    await expect(page.getByText("Reply to tab job.")).toBeVisible();

    // Hide a tab: it leaves the strip (and the strip goes with one thread left); + starts a new thread.
    await tabs.getByRole("button", { name: "Hide tab job" }).click();
    await expect(page.getByText("Main reply.")).toBeVisible();
    await expect(tabs).toHaveCount(0);
    await newThread(page, gateway, "another job");
    await expect(tabs.getByRole("tab", { name: "another job" })).toHaveAttribute("aria-selected", "true");
    await expect(tabs.getByRole("tab", { name: "tab job" })).toHaveCount(0);
    await tabs.getByRole("button", { name: "New thread" }).click();
    await expect(header(page)).toContainText("New conversation");
  });
});
