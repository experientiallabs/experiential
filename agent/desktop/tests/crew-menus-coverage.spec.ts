import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, openWorkspaceEntry } from "./crew-helpers.js";

const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
async function bots(page: Page, names: string[]): Promise<void> {
  await page.evaluate(async (list) => {
    for (const [index, name] of list.entries()) await window.desktop.crew.saveBot(null, { name, role: "Planner", personality: "", model: "experiential-large", color: index ? "blue" : "green" });
  }, names);
  await page.reload();
  await expect(sidebar(page).getByRole("button", { name: names[0], exact: true })).toBeVisible();
}
async function send(page: Page, text: string): Promise<void> {
  const box = page.getByRole("textbox", { name: "Message" });
  await box.fill(text);
  await box.press("Enter");
}
const inboxCount = (page: Page) => sidebar(page).locator(".crew-inbox-row .ui-badge");

test("Crew menus: the chat's menu, the panel's thread search, the automation dialog, Problems, the account menu and the Inbox count", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-menus-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway, (next) => expect(next.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    await app.evaluate(({ shell }) => { (globalThis as unknown as { opened: string[] }).opened = []; shell.openExternal = async (url) => { (globalThis as unknown as { opened: string[] }).opened.push(url); }; });
    await bots(page, ["Ada", "Bo"]);
    await sidebar(page).getByRole("button", { name: "Ada", exact: true }).click();
    gateway.script([{ text: "Hello from Ada." }]);
    await send(page, "Hello");
    await expect(page.getByText("Hello from Ada.")).toBeVisible({ timeout: 30_000 });

    // The chat's own menu: every entry, the Inspector opens and closes, Copy as Markdown copies.
    await page.getByRole("button", { name: "Ada menu" }).click();
    const menu = page.getByRole("menu");
    for (const name of ["Find in conversation", "Start fresh", "Compact context", "Copy as Markdown", "Download as .md", "Rename…", "Settings…", "Activity", "Inspector"]) {
      await expect(menu.getByRole("menuitem", { name, exact: true })).toBeVisible();
    }
    await page.screenshot({ path: testInfo.outputPath("chat-menu.png") });
    await menu.getByRole("menuitem", { name: "Copy as Markdown", exact: true }).click();
    await expect.poll(() => app!.evaluate(({ clipboard }) => clipboard.readText())).toContain("Hello from Ada.");
    await page.getByRole("button", { name: "Ada menu" }).click();
    await page.getByRole("menu").getByRole("menuitem", { name: "Inspector", exact: true }).click();
    const inspector = page.getByRole("dialog", { name: "Inspector" });
    await expect(inspector).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(inspector).toHaveCount(0);

    // The panel's threads: search narrows the list; with one thread there is nothing to select between.
    await page.locator(".crew-bp-tabs").getByRole("tab", { name: "Threads", exact: true }).click();
    await expect(page.locator(".crew-bp-toggle", { hasText: "Select threads" })).toHaveCount(0);
    const search = page.getByRole("searchbox", { name: "Search Ada's threads" });
    await search.fill("zzz");
    await expect(page.locator(".crew-bp-empty")).toBeVisible();
    await search.fill("");

    // New automation: one primary action, and the quiet way to fill it in yourself.
    await sidebar(page).getByRole("button", { name: "New", exact: true }).click();
    await page.getByRole("menuitem", { name: "New automation", exact: true }).click();
    const create = page.getByRole("dialog", { name: "What should happen?" });
    await expect(create.getByRole("button", { name: "Set it up", exact: true })).toBeDisabled();
    await create.getByRole("textbox").fill("Every morning, sum up the news");
    await expect(create.getByRole("button", { name: "Set it up", exact: true })).toBeEnabled();
    await create.getByRole("button", { name: "Set it up yourself" }).click();
    await expect(create).toHaveCount(0);
    await page.keyboard.press("Escape");
    await page.keyboard.press("Escape");

    // Problems shows who they go to only once there are problems.
    await openWorkspaceEntry(page, "Problems to look at");
    await expect(page.getByText("Report problems to")).toHaveCount(0);
    await sidebar(page).getByRole("button", { name: "Home", exact: true }).click();

    // The account menu: credits open the platform, switching account is offered.
    await page.locator(".account-footer button").first().click();
    await expect(page.getByRole("menuitem", { name: "Switch account" })).toBeVisible();
    await page.getByRole("menuitem", { name: "Credits and plan" }).click();
    await expect.poll(() => app!.evaluate(() => (globalThis as unknown as { opened: string[] }).opened.length)).toBe(1);

    // The Inbox count is what needs you and is not on screen: an approval in the open chat is not counted.
    await sidebar(page).getByRole("button", { name: "Ada", exact: true }).click();
    gateway.script([{ calls: [{ name: "write", arguments: { path: "a.md", content: "a" } }] }, { text: "done" }]);
    await send(page, "Write a.md");
    await expect(page.getByRole("region", { name: "Tool approval" })).toBeVisible({ timeout: 30_000 });
    await expect(inboxCount(page)).toHaveCount(0);
    await sidebar(page).getByRole("button", { name: "Bo", exact: true }).click();
    await expect(inboxCount(page)).toHaveText("1");
    // An ordinary reply in another chat makes the row bold but adds no number.
    gateway.script([{ text: "Bo here." }]);
    await send(page, "Hi Bo");
    await expect(page.getByText("Bo here.")).toBeVisible({ timeout: 30_000 });
    await expect(inboxCount(page)).toHaveText("1");
    await page.screenshot({ path: testInfo.outputPath("inbox-count.png") });
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew: a new bot with no models says to sign in, and cannot be created", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-no-models-"));
  const gateway = await startFakeGateway([], []);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway, (next) => expect(next.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    await page.keyboard.press("ControlOrMeta+N");
    const dialog = page.getByRole("dialog", { name: "New bot" });
    await dialog.getByRole("textbox", { name: "Name" }).fill("Ada");
    await expect(dialog.getByText("Sign in to pick a model.")).toBeVisible();
    await expect(dialog.getByRole("button", { name: "Create bot" })).toBeDisabled();
    await expect(dialog.getByText("Model must contain")).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("new-bot-no-models.png") });
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew: a bot opened while the ready crew is being made stays open when the crew's channel is ready", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-pick-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway, (next) => expect(next.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    await page.getByRole("button", { name: "Create this crew" }).click();
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    await expect(sidebar(page).getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
    // The channel arrived after Nova was opened: Nova stays.
    await page.waitForTimeout(1_000);
    await expect(page.getByRole("heading", { name: "Say hi to Nova" })).toBeVisible();
    // Left alone, the ready crew opens its channel.
    await app.close(); app = undefined;
    const fresh = await mkdtemp(join(tmpdir(), "exp-desktop-crew-pick-2-"));
    ({ app, page } = await launchCrew(fresh, gateway, (next) => expect(next.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    await page.getByRole("button", { name: "Create this crew" }).click();
    await expect(page.getByRole("heading", { name: "Launch team is ready" })).toBeVisible();
    await rm(fresh, { recursive: true, force: true }).catch(() => {});
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
