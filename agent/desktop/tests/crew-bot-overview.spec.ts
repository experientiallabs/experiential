import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";

/** A bot's overview at the head of its settings: setup ideas, Set up with the bot, Does / Can reach / Won't, recent changes with Undo, and the blurb. */
test.describe.configure({ timeout: 240_000 });

const sidebarOf = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const anyRow = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name: new RegExp(`^${name}(,|$)`) }).first();
const roster = (page: Page) => page.evaluate(() => window.desktop.crew.roster());
const idle = (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 60_000 }).toBe(0);
const SETUP = "Help me set you up. Ask me a few short questions about what I need from you, then suggest your role, standing instructions and working folder.";

async function withCrew(body: (context: { app: ElectronApplication; page: Page; gateway: FakeGateway; errors: string[] }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-overview-"));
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

test("Crew bot overview: setup ideas open their field, Set up with the bot asks in its chat, and Does / Won't say what it does", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    // A bot with only a name.
    await page.evaluate(() => window.desktop.crew.saveBot(null, { name: "Ivy", role: "", personality: "", model: "experiential-large", color: "green" }));
    await page.reload();
    await anyRow(page, "Ivy").click();
    await openBotSettings(page);
    const settings = page.locator("aside.crew-settings");
    const ideas = settings.getByRole("region", { name: "Setup ideas" });
    await ideas.getByRole("button", { name: "Give it a role" }).click();
    const role = settings.getByRole("textbox", { name: "Role" });
    await expect(role).toBeFocused();
    await role.fill("Planner");
    await role.press("Tab");
    await settings.locator(".crew-settings-page-back").click();
    await expect(ideas.getByRole("button", { name: "Give it a role" })).toHaveCount(0);
    // Won't: no connected apps; Does: nothing scheduled yet.
    await expect(settings.getByLabel("Won't", { exact: true })).toContainText("Has no connected apps.");
    await expect(settings.getByLabel("Does", { exact: true })).toContainText("Nothing scheduled or learned yet.");

    // Set up with the bot: the settings close and the bot gets the setup message.
    gateway.script([{ text: "What should I help with?" }]);
    await ideas.getByRole("button", { name: "Set up with the bot" }).click();
    await expect(settings).toHaveCount(0);
    await expect(page.getByRole("main").getByText("What should I help with?")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(JSON.stringify((gateway.completions().at(-1)!.messages as { role: string }[]).filter((entry) => entry.role === "user").at(-1))).toContain(SETUP);

    // A daily automation shows under Does.
    await page.evaluate(async () => {
      const id = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!.id;
      await window.desktop.crew.invoke("automations", "save", null, { name: "Daily brief", instructions: "Brief me.", chat: { kind: "bot", id }, schedule: { kind: "daily", time: "09:00" }, timeZone: "UTC" });
    });
    await anyRow(page, "Nova").click();
    await openBotSettings(page);
    await expect(page.locator("aside.crew-settings").getByLabel("Does", { exact: true })).toContainText("Daily brief");
    expect(errors).toEqual([]);
  });
});

test("Crew bot overview: recent changes list the model and the role, Undo brings the model back, and the blurb reaches list_bots", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    await anyRow(page, "Nova").click();
    await openBotSettings(page, "Model");
    const settings = page.locator("aside.crew-settings");
    await settings.getByRole("button", { name: /^Choose model/ }).first().click();
    await page.getByRole("dialog", { name: "Choose a model" }).getByRole("option", { name: /experiential-small/ }).click();
    await expect.poll(async () => (await roster(page)).bots.find((bot) => bot.name === "Nova")!.model).toBe("experiential-small");
    await openBotSettings(page, "Identity");
    const role = settings.getByRole("textbox", { name: "Role" });
    await role.fill("Architect");
    // The blurb: one line other bots read.
    await settings.getByRole("textbox", { name: "Blurb" }).fill("Owns the system design.");
    await settings.getByRole("textbox", { name: "Blurb" }).press("Tab");
    await settings.locator(".crew-settings-page-back").click();
    const changes = settings.getByRole("region", { name: "Recent changes" });
    await expect(changes).toContainText("Model set to experiential-small");
    await expect(changes).toContainText("Changed its profile");
    await changes.getByRole("listitem").filter({ hasText: "Model set to experiential-small" }).getByRole("button", { name: /^Undo change from/ }).click();
    await expect.poll(async () => (await roster(page)).bots.find((bot) => bot.name === "Nova")!.model).toBe("experiential-large");

    gateway.script([{ calls: [{ name: "list_bots", arguments: {} }] }, { text: "Listed." }]);
    await anyRow(page, "Orin").click();
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Who is on the team?");
    await input.press("Enter");
    await expect(page.getByRole("main").getByText("Listed.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const tool = (gateway.completions().at(-1)!.messages as { role: string; content: unknown }[]).filter((entry) => entry.role === "tool");
    expect(JSON.stringify(tool)).toContain("Owns the system design.");
    expect(errors).toEqual([]);
  });
});

test("Crew bot overview: a new bot's setup card, learned skills under Does, Where it works, Connect, and the notify switch", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    await page.evaluate(() => window.desktop.crew.saveBot(null, { name: "Ivy", role: "", personality: "", model: "experiential-large", color: "green" }));
    await page.reload();
    await anyRow(page, "Ivy").click();
    // Under the new bot's empty chat: a card to set it up with its help.
    const card = page.getByRole("region", { name: "Set up Ivy" });
    await expect(card).toBeVisible();
    gateway.script([{ text: "Tell me what you need." }]);
    await card.getByRole("button", { name: "Set up with the bot" }).click();
    await expect(page.getByRole("main").getByText("Tell me what you need.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain(SETUP);

    // A learned skill shows under Does; Where it works opens the Screen section; the notify switch turns its notices off.
    const ivy = (await roster(page)).bots.find((bot) => bot.name === "Ivy")!;
    await page.evaluate((id) => window.desktop.saveSkill(id, "chat", { name: "weekly-digest", description: "Sums up the week", instructions: "Sum up the week." }, true), ivy.conversationId);
    await openBotSettings(page);
    const settings = page.locator("aside.crew-settings");
    await expect(settings.getByLabel("Does", { exact: true })).toContainText("weekly-digest");
    await expect(settings.getByLabel("Connect", { exact: true })).toContainText("Webhooks: 0");
    const notify = settings.getByRole("switch", { name: "Notify me" }).or(settings.getByRole("checkbox", { name: "Notify me" })).first();
    await expect(notify).toBeChecked();
    await notify.click();
    await expect(notify).not.toBeChecked();
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.invoke("shell", "status")) as { bots: Record<string, { notify: string }> }).bots[ivy.id]!.notify).toBe("off");
    await settings.getByLabel("Where it works", { exact: true }).getByRole("button").click();
    await expect(settings.getByRole("region", { name: "Screen", exact: true })).toBeVisible();
    expect(errors).toEqual([]);
  });
});
