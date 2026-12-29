/**
 * What a check against the hosted platform found, each proven on fakes that answer in production's shape:
 * the paged `/api/models` catalog with its nested `model` rows, alias names, a scheduled run showing in
 * the open chat, Keep on, a cloud bot whose agent is gone, file sizes and downloads, where a memory was
 * saved, and an app connected for the app but not given to a bot.
 */
import { expect, test, type Locator, type Page } from "@playwright/test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { catalogRow } from "../../src/testing/fake-catalog.js";
import type { FakeCloudAgents } from "../../src/testing/fake-cloud-agents.js";
import { agentNamed, answerSave, chat, cloudMenuItem, createAgent, KEY, panel, withCloud } from "./cloud-helpers.js";
import { botId, sidebar, withAutoApp } from "./crew-auto-helpers.js";
import { newFromMenu, starterCrew } from "./crew-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";

test.describe.configure({ timeout: 180_000 });

const NAME = "Night owl";
const crewRow = (page: Page, name = NAME): Locator => page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: new RegExp(`^${name}`) }).first();
const id = (cloud: FakeCloudAgents, name = NAME) => agentNamed(cloud, name).agentId;

/** The starter crew plus the cloud bot "Night owl", its chat open. */
async function cloudBot(page: Page): Promise<void> {
  await starterCrew(page);
  await newFromMenu(page, "New cloud bot…");
  const dialog = page.getByRole("dialog", { name: "New cloud bot" });
  await dialog.getByLabel("Name").fill(NAME);
  await dialog.getByRole("button", { name: "Create" }).click();
  await expect(chat(page).getByTestId("cloud-empty")).toContainText(NAME);
}

test("cloud create: every page of the catalog is read, only agent models are offered, and the recommended one shows by its name", async () => {
  // More models than one page holds, the recommended one on the second page, and a speech model the platform also admits.
  const many = Array.from({ length: 1_100 }, (_, index) => ({ slug: `chat-${index}`, display_name: `Chat ${index}` }));
  await withCloud({ variant: "classic", before: async (cloud) => cloud.setModels([...many,
    { slug: "deepgram-aura-2", display_name: "Deepgram Aura-2", input_modalities: ["text"], output_modalities: ["audio"], supported_params: {} },
    { slug: "claude-opus-5.5", display_name: "Claude Opus 5.5", preferred_rank: 0 }]) }, async ({ page, cloud }) => {
    await page.getByRole("button", { name: "New cloud session" }).click();
    const dialog = page.getByRole("dialog", { name: "New cloud session" });
    await expect(dialog.getByRole("button", { name: "Model: Claude Opus 5.5" })).toBeVisible({ timeout: 15_000 });
    expect(cloud.calls("GET", "/api/models").map((call) => call.query.offset)).toEqual(expect.arrayContaining(["0", "1000"]));
    await dialog.getByRole("button", { name: "Model: Claude Opus 5.5" }).click();
    const menu = page.getByRole("menu", { name: "Model" });
    await expect(menu.getByRole("menuitemcheckbox")).toHaveCount(1_101);
    await expect(menu.getByRole("menuitemcheckbox", { name: "Deepgram Aura-2" })).toHaveCount(0);
    await page.keyboard.press("Escape");
  });
});

test("classic picker: an alias shows the model it serves, by name", async () => {
  await withCloud({ variant: "classic", before: async (_cloud, gateway) => {
    gateway.setModels(["experiential-large", "gpt-6.2-sol"].map((model) => ({ id: model, object: "model", created: 0, owned_by: "exp" })));
    gateway.setCatalog([catalogRow({ slug: "gpt-6.2-sol", display_name: "GPT-6.2 Sol" })], {}, { "experiential-large": "gpt-6.2-sol" });
  } }, async ({ page, gateway }) => {
    await expect.poll(() => gateway.requests.some((request) => request.path === "/api/v1/models")).toBe(true);
    await expect(page.getByRole("button", { name: /^Choose model/ })).toContainText("GPT-6.2 Sol", { timeout: 15_000 });
    await expect(page.getByRole("button", { name: /^Choose model/ })).not.toContainText("experiential-large");
  });
});

test("Crew cloud chat: a scheduled run shows in the open chat without switching away", async () => {
  await withCloud({ variant: "crew" }, async ({ page, cloud }) => {
    await cloudBot(page);
    const patched = await fetch(`${cloud.origin}/api/cloud-agents/${id(cloud)}`, { method: "PATCH", headers: { authorization: `Bearer ${KEY}`, "content-type": "application/json" },
      body: JSON.stringify({ schedule: { intervalSeconds: 3600, prompt: "Reply with the word scheduled", enabled: true } }) });
    expect(patched.status).toBe(200);
    cloud.scriptNextRun(id(cloud), [{ type: "text", delta: "scheduled" }, { type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 0 }]);
    expect(cloud.fireSchedule(id(cloud))).not.toBeNull();
    // The run ends before the app next reads the list: only the schedule's last run changes, and the chat still shows the turn.
    await expect(chat(page).getByText("Reply with the word scheduled")).toBeVisible({ timeout: 60_000 });
    await expect(chat(page).getByText("scheduled", { exact: true })).toBeVisible();
  });
});

test("Crew cloud: Keep on shows at once from the answer, and the list is read again promptly", async () => {
  await withCloud({ variant: "crew" }, async ({ page, cloud }) => {
    await cloudBot(page);
    const header = page.getByTestId("cloud-header");
    await expect(header).toContainText("Sleeping");
    await cloudMenuItem(page, NAME, /^Keep on/, panel(page));
    // From the PATCH answer, well before the next list read (30 s when idle) or the machine's report.
    await expect(header).toContainText("Kept on", { timeout: 5_000 });
    // The machine reports Keep on late: the app reads the list every few seconds meanwhile, not at the 30-second idle poll.
    const lists = () => cloud.calls("GET", "/api/cloud-agents").length;
    const before = lists();
    await expect.poll(lists, { timeout: 8_000 }).toBeGreaterThanOrEqual(before + 2);
    await expect(header).not.toContainText("Sleeping");
  });
});

test("Crew cloud: deleting the bot removes it; an agent deleted elsewhere is marked gone and can be removed", async () => {
  await withCloud({ variant: "crew" }, async ({ page, cloud }) => {
    await cloudBot(page);
    // Our own delete: the bot leaves the roster.
    await cloudMenuItem(page, NAME, "Delete…", panel(page));
    await page.getByRole("alertdialog", { name: `Delete ${NAME}?` }).getByRole("button", { name: "Delete" }).click();
    await expect(crewRow(page)).toHaveCount(0);

    // Deleted elsewhere (another device, the classic app): the row says so and the bot can go.
    await newFromMenu(page, "New cloud bot…");
    const dialog = page.getByRole("dialog", { name: "New cloud bot" });
    await dialog.getByLabel("Name").fill("Lark");
    await dialog.getByRole("button", { name: "Create" }).click();
    await expect(chat(page).getByTestId("cloud-empty")).toContainText("Lark");
    const gone = await fetch(`${cloud.origin}/api/cloud-agents/${id(cloud, "Lark")}`, { method: "DELETE", headers: { authorization: `Bearer ${KEY}` } });
    expect(gone.ok).toBe(true);
    await expect(crewRow(page, "Lark").locator('[data-cloud-state="gone"]')).toHaveCount(1, { timeout: 60_000 });
    await expect(page.getByTestId("cloud-gone")).toBeVisible();
    await page.getByTestId("cloud-gone").getByRole("button", { name: "Remove bot" }).click();
    await expect(crewRow(page, "Lark")).toHaveCount(0);
  });
});

test("cloud Files: sizes read like the rest of the app, and a download says where it went", async () => {
  const downloads = await mkdtemp(join(tmpdir(), "exp-cloud-livefix-"));
  try {
    await withCloud({ variant: "classic", before: async (cloud) => { await createAgent(cloud, { name: "Digest" }); cloud.setFiles(id(cloud, "Digest"), { "README.md": "Hello from the cloud.\n" }); } }, async ({ app, page }) => {
      await page.getByTestId("cloud-sidebar").getByRole("button", { name: /^Digest, cloud session/ }).click();
      await cloudMenuItem(page, "Digest", "Files…");
      const files = page.getByRole("dialog", { name: "Files of Digest" }).getByTestId("cloud-files");
      const row = files.locator('[data-entry="README.md"]');
      await expect(row.locator(".cloud-file-size")).toHaveText("22 B");
      const target = join(downloads, "README.md");
      await answerSave(app, target);
      await row.getByRole("button", { name: "Download README.md" }).click();
      await expect.poll(() => readFile(target, "utf8").catch(() => "")).toBe("Hello from the cloud.\n");
      const line = files.locator(".cloud-files-saved");
      await expect(line).toHaveText(`Saved to ${target}Show in folder`);
      // Shows the saved file in the file manager (a no-op headless); a path it did not save is refused.
      await line.getByRole("button", { name: "Show in folder" }).click();
      expect(await page.evaluate(() => window.desktop.cloud.revealSaved("/etc/hosts"))).toMatchObject({ ok: false });
    });
  } finally { await rm(downloads, { recursive: true, force: true }); }
});

test("Crew memory: a fact saved to About you says so, and the link opens About you", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script([{ calls: [{ name: "memory_update", arguments: { action: "prefer", text: "Likes plans organized by day" } }] }, { text: "Noted." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Remember that I like plans organized by day");
    await input.press("Enter");
    await expect(page.getByText("Noted.")).toBeVisible({ timeout: 30_000 });
    const line = page.locator("[data-line='memory']");
    await expect(line).toHaveAttribute("data-saved-to", "person");
    await expect(line).toContainText("Saved to About you. Every bot will remember this.");
    await expect(line).not.toContainText("Nova will remember this.");
    await line.getByRole("button", { name: "See About you" }).click();
    const settings = page.getByRole("dialog", { name: "Settings" });
    await expect(settings.getByRole("region", { name: "About you" }).first()).toBeVisible();
  }, { EXP_CODE_DESKTOP_DISCOVERY: "on" });
});

test("Crew bot overview: an app connected for the app but not given to the bot is named, not 'no connected apps'", async () => {
  await withAutoApp(async ({ page }) => {
    await page.evaluate((command) => window.desktop.addCustomServer({ name: "Fixture", transport: "stdio", command: "node", args: [command] }, { enabled: true }), resolve("tests/fixtures/stdio-mcp-server.mjs"));
    await expect.poll(() => page.evaluate(async () => (await window.desktop.connectors()).some((row) => row.name === "Fixture" && row.connectionId)), { timeout: 60_000 }).toBe(true);
    expect(await botId(page, "Nova")).toBeTruthy();
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    await openBotSettings(page);
    const wont = page.locator("aside.crew-settings").getByLabel("Won't", { exact: true });
    await expect(wont).toContainText("Can't use your connected apps yet (Fixture).");
    await expect(wont).not.toContainText("Has no connected apps.");
  });
});
