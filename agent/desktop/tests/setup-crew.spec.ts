import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { runPaletteCommand } from "./crew-helpers.js";
import { allText, answerDialogs, claudeCodeHome, launchSetup, put, SECRETS, shot, TEST_BOT_APP } from "./setup-helpers.js";

const MODELS = ["experiential-large", "experiential-medium", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const roster = (page: Page) => page.evaluate(() => window.desktop.crew.roster());
const skills = (page: Page) => page.evaluate(async () => (await window.desktop.crew.invoke("skills", "snapshot") as { items: Array<{ name: string; location: string; on: boolean; origin: string }> }).items
  .filter((item) => item.origin === "imported").map((item) => ({ name: item.name, location: item.location.startsWith("bot:") ? "bot" : item.location, on: item.on })));
const botMemory = (page: Page, botId: string) => page.evaluate(async (id) => (await window.desktop.crew.invoke("memory", "read", { kind: "bot", id }, "MEMORY.md") as { text: string }).text, botId);
const about = (page: Page) => page.evaluate(async () => (await window.desktop.crew.invoke("memory", "read", { kind: "person" }, "ABOUT.md") as { text: string }).text);

async function finishOnboarding(page: Page, name = "Sam") {
  const welcome = page.getByRole("dialog", { name: "Welcome to Crew" });
  await welcome.getByRole("textbox", { name: "What should your bots call you?" }).fill(name);
  await welcome.getByRole("button", { name: "Continue" }).click();
}

test("Crew first run: Start fresh makes one bot with our own name check, no color choice and the recommended model", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-setup-crew-fresh-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchSetup(root, gateway, "crew"));
    const start = page.getByRole("dialog", { name: "How do you want to start?" });
    await expect(start).toBeVisible();
    // The empty "Build your crew" page is not drawn behind the setup.
    await expect(page.getByRole("heading", { name: "Build your crew" })).toHaveCount(0);
    await shot(app, page, "crew-01-start");
    await start.getByRole("button", { name: "Start fresh" }).click();
    await finishOnboarding(page);
    const bot = page.getByRole("dialog", { name: "Your first bot" });
    await expect(bot.getByRole("group", { name: "Color" })).toHaveCount(0);
    await expect(bot.getByRole("button", { name: "Change model" })).toBeVisible();
    await expect(bot.getByRole("combobox")).toHaveCount(0);
    await shot(app, page, "crew-02-first-bot");
    await bot.getByRole("button", { name: "Create bot" }).click();
    await expect(bot.getByRole("alert")).toHaveText("Give the bot a name.");
    expect(await bot.getByRole("textbox", { name: "Name" }).evaluate((input: HTMLInputElement) => input.validity.valid)).toBe(true);
    await shot(app, page, "crew-03-name-error");
    await bot.getByRole("textbox", { name: "Name" }).fill("Kit");
    await bot.getByRole("button", { name: "Create bot" }).click();
    await page.getByRole("dialog", { name: "Stay in the loop" }).getByRole("button", { name: "Start chatting" }).click();
    await expect(page.getByRole("dialog")).toHaveCount(0);
    expect((await roster(page)).bots.map((entry) => [entry.name, entry.model])).toEqual([["Kit", "experiential-large"]]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew first run: brings Claude Code's subagents in as bots, skills off, instructions into About, and no secret", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-setup-crew-claude-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    await claudeCodeHome(root);
    let page: Page;
    ({ app, page } = await launchSetup(root, gateway, "crew"));
    const start = page.getByRole("dialog", { name: "How do you want to start?" });
    await expect(start.getByRole("button", { name: /Claude Code/ })).toContainText("Bots 2");
    await start.getByRole("button", { name: /Claude Code/ }).click();
    const review = page.getByRole("dialog", { name: "Review what comes in" });
    const bots = review.getByRole("region", { name: "Bots" });
    await expect(bots).toContainText("reviewer");
    await bots.locator(".setup-item", { hasText: "writer" }).getByRole("checkbox").uncheck();
    await expect(bots.getByRole("checkbox", { name: "All Bots" })).not.toBeChecked();
    await shot(app, page, "crew-04-review");
    await review.getByRole("button", { name: "Import" }).click();
    const done = page.getByRole("dialog", { name: "Brought in" });
    await expect(done.getByRole("button", { name: "Open reviewer" })).toBeVisible();
    await shot(app, page, "crew-05-done");
    await done.getByRole("button", { name: "Continue" }).click();
    await finishOnboarding(page);
    // The bots came in, so the first-bot step is not asked.
    await page.getByRole("dialog", { name: "Stay in the loop" }).getByRole("button", { name: "Start chatting" }).click();
    const crew = await roster(page);
    expect(crew.bots.map((entry) => [entry.name, entry.role, entry.model])).toEqual([["reviewer", "Reviews pull requests for bugs", "experiential-large"]]);
    expect(crew.bots[0]!.personality).toContain("list bugs first");
    expect(await skills(page)).toEqual(expect.arrayContaining([{ name: "changelog", location: "library", on: false }, { name: "ship", location: "library", on: false }]));
    expect(await about(page)).toContain("I write TypeScript.");
    for (const secret of SECRETS) expect(await allText(join(root, "app"))).not.toContain(secret);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew: bots found on this computer come in with memory and paused automations; a name already here can be kept or replaced", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-setup-crew-bots-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const folder = join(root, TEST_BOT_APP);
    await put(join(folder, "bots.json"), JSON.stringify([
      { id: "b1", name: "Ada", title: "Researcher", soul: "Careful and thorough.", color: "blue" },
      { id: "b2", name: "Bo", title: "Writer", soul: "Writes drafts." },
    ]));
    await put(join(folder, "config.json"), JSON.stringify({ apiKey: SECRETS[0] }));
    await put(join(folder, "workspaces", "b1", "MEMORY.md"), "- Ada's team ships on Fridays.\n- The style guide is in Notion.\n- Weekly sync is Monday.\n");
    await put(join(folder, "routines.json"), JSON.stringify({ routines: [{ id: "r1", name: "Morning digest", prompt: "Summarize the news.", botId: "b1", schedule: { type: "daily", time: "08:00", weekdays: [] } }] }));
    let page: Page;
    ({ app, page } = await launchSetup(root, gateway, "crew", { EXP_CODE_DESKTOP_ONBOARDING: "off" }));
    await page.evaluate(() => window.desktop.crew.saveBot(null, { name: "Ada", role: "Mine", personality: "Different soul.", model: "experiential-small", color: "green" }));
    await runPaletteCommand(page, "Import setup…");
    const start = page.getByRole("dialog", { name: "Import" });
    await start.getByRole("button", { name: /Bots found on this computer/ }).click();
    const review = page.getByRole("dialog", { name: "Review what comes in" });
    const ada = review.getByRole("region", { name: "Bots" }).locator(".setup-item", { hasText: "Ada" });
    await expect(ada.getByRole("radio", { name: "Keep both" })).toBeChecked();
    await expect(review.getByRole("region", { name: "Memory" })).toContainText("Notes: 3");
    await expect(review.getByRole("region", { name: "Automations" })).toContainText("Morning digest");
    await shot(app, page, "crew-06-bots-found");
    await review.getByRole("button", { name: "Import" }).click();
    await page.getByRole("dialog", { name: "Brought in" }).getByRole("button", { name: "Done" }).click();
    const crew = await roster(page);
    expect(crew.bots.map((entry) => entry.name).sort()).toEqual(["Ada", "Ada 2", "Bo"]);
    const imported = crew.bots.find((entry) => entry.name === "Ada 2")!;
    expect(await botMemory(page, imported.id)).toContain("ships on Fridays");
    const automations = await page.evaluate(async () => (await window.desktop.crew.invoke("automations", "snapshot") as { automations: Array<{ name: string; enabled: boolean }> }).automations);
    expect(automations.map((entry) => [entry.name, entry.enabled])).toEqual([["Morning digest", false]]);
    expect(await allText(join(root, "app"))).not.toContain(SECRETS[0]);

    // Again, now replacing the one already here.
    await runPaletteCommand(page, "Import setup…");
    await page.getByRole("dialog", { name: "Import" }).getByRole("button", { name: /Bots found on this computer/ }).click();
    const again = page.getByRole("dialog", { name: "Review what comes in" });
    await again.getByRole("checkbox", { name: "Bo Writer" }).uncheck();
    await again.getByRole("region", { name: "Bots" }).locator(".setup-item", { hasText: "Ada" }).getByRole("radio", { name: "Replace" }).click();
    for (const group of ["Memory", "Automations"]) await again.getByRole("checkbox", { name: `All ${group}` }).uncheck();
    await again.getByRole("button", { name: "Import" }).click();
    await page.getByRole("dialog", { name: "Brought in" }).getByRole("button", { name: "Done" }).click();
    const replaced = (await roster(page)).bots.find((entry) => entry.name === "Ada")!;
    expect(replaced.personality).toBe("Careful and thorough.");
    expect((await roster(page)).bots).toHaveLength(3);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew: export everything then import it on a fresh profile brings bots, memory and skills back, with no secret in the file", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-setup-crew-export-"));
  const fresh = await mkdtemp(join(tmpdir(), "exp-desktop-setup-crew-fresh-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchSetup(root, gateway, "crew", { EXP_CODE_DESKTOP_ONBOARDING: "off" }));
    const nova = await page.evaluate(() => window.desktop.crew.saveBot(null, { name: "Nova", role: "Research", personality: "Cites sources.", model: "experiential-small", color: "teal" }));
    await page.evaluate(async (id) => {
      await window.desktop.crew.invoke("memory", "add", { kind: "bot", id }, "The client is Acme.");
      await window.desktop.crew.invoke("skills", "create", `bot:${id}`, { name: "cite", description: "Cite sources.", instructions: "Always cite." });
    }, nova.id);
    await page.evaluate(() => window.desktop.addCustomServer({ name: "docs", transport: "http", url: "https://docs.example.com/mcp", headers: { Authorization: "Bearer sk-live-planted-0001" } }, { enabled: false }));
    const file = join(root, "Documents", "my-setup.crew.md");
    await put(file, "");
    await answerDialogs(app, { save: file });
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const sheet = page.getByRole("dialog", { name: "Settings", exact: true });
    await sheet.getByRole("tab", { name: "Import and export" }).click();
    await expect(sheet.getByRole("switch", { name: "Include memory" })).toBeChecked();
    await shot(app, page, "crew-07-settings");
    await sheet.locator('[data-action="setup-export"]').click();
    await expect(sheet.getByText(`Saved to ${file}`)).toBeVisible();
    const text = await readFile(file, "utf8");
    expect(text).toContain("The client is Acme.");
    expect(text).toContain("Always cite.");
    for (const secret of SECRETS) expect(text).not.toContain(secret);
    // Per-bot export from the bot's menu.
    const single = join(root, "Documents", "nova.crew.md");
    await answerDialogs(app, { save: single });
    await page.keyboard.press("Escape");
    await expect(sheet).toHaveCount(0);
    // Bots made through the test door reach the window with the roster's own change event.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "crew-roster" }));
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click({ button: "right" });
    const menu = page.getByRole("menu", { name: "Nova actions" });
    await menu.first().getByRole("menuitem", { name: "More", exact: true }).click();
    await menu.getByRole("menuitem", { name: "Share and save", exact: true }).click();
    await menu.getByRole("menuitem", { name: "Export bot…", exact: true }).click();
    await expect.poll(async () => (await readFile(single, "utf8").catch(() => "")).includes("kind: setup")).toBe(true);
    await app.close(); app = undefined;

    // A fresh profile: the first run's Import a file brings it all back.
    let freshPage: Page;
    ({ app, page: freshPage } = await launchSetup(fresh, gateway, "crew"));
    await answerDialogs(app, { open: file });
    await freshPage.getByRole("dialog", { name: "How do you want to start?" }).getByRole("button", { name: "Import a file" }).click();
    const review = freshPage.getByRole("dialog", { name: "Review what comes in" });
    await expect(review.getByRole("region", { name: "Connectors" })).toContainText("Needs sign-in");
    await review.getByRole("button", { name: "Import" }).click();
    await freshPage.getByRole("dialog", { name: "Brought in" }).getByRole("button", { name: "Continue" }).click();
    await finishOnboarding(freshPage);
    await freshPage.getByRole("dialog", { name: "Stay in the loop" }).getByRole("button", { name: "Start chatting" }).click();
    const back = (await roster(freshPage)).bots.find((entry) => entry.name === "Nova")!;
    expect(back).toMatchObject({ role: "Research", personality: "Cites sources.", model: "experiential-small", color: "teal" });
    expect(await botMemory(freshPage, back.id)).toContain("The client is Acme.");
    expect(await skills(freshPage)).toEqual([{ name: "cite", location: "bot", on: false }]);
    const docs = (await freshPage.evaluate(() => window.desktop.connectors())).find((entry) => entry.name === "docs")!;
    expect(docs.server?.headerNames).toEqual(["Authorization"]);
    for (const secret of SECRETS) expect(await allText(join(fresh, "app"))).not.toContain(secret);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true }); await rm(fresh, { recursive: true, force: true });
  }
});
