/** Cloud bots in Crew: who sees them, New cloud bot ("+", ⌘K, the start screen), and Move to cloud. */
import { expect, test, type Locator, type Page } from "@playwright/test";
import { agentNamed, capabilitiesRead, chat, composerBox, localBot, sendCloud, withCloud } from "./cloud-helpers.js";
import { newFromMenu, runPaletteCommand, starterCrew } from "./crew-helpers.js";

const crewNav = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const botRow = (page: Page, name: string): Locator => crewNav(page).getByRole("button", { name: new RegExp(`^${name}`) }).first();
const cloudMark = (row: Locator, state: string) => row.locator(`[role=img][aria-label="Cloud session, ${state}"]`);
const roster = (page: Page) => page.evaluate(() => window.desktop.crew.roster());

async function moreMenuOf(page: Page, name: string): Promise<Locator> {
  await botRow(page, name).click({ button: "right" });
  await page.getByRole("menuitem", { name: "More" }).click();
  return page.getByRole("menu").last();
}

for (const [label, cloud] of [["turned off for the account", { enabled: false }], ["an older server without capabilities (404)", { capabilitiesStatus: 404 as const }]] as const) {
  test(`Crew: cloud bots are hidden when ${label}`, async () => {
    await withCloud({ variant: "crew", cloud }, async ({ page, cloud: fake }) => {
      await starterCrew(page);
      await capabilitiesRead(fake);
      await crewNav(page).getByRole("button", { name: "New", exact: true }).click();
      await expect(page.getByRole("menuitem").first()).toBeVisible();
      await expect(page.getByRole("menuitem", { name: "New cloud bot…" })).toHaveCount(0);
      await page.keyboard.press("Escape");
      const more = await moreMenuOf(page, "Nova");
      await expect(more.getByRole("menuitem").first()).toBeVisible();
      await expect(page.getByRole("menuitem", { name: "Move to cloud…" })).toHaveCount(0);
      await page.keyboard.press("Escape");
      await page.keyboard.press("Escape");
      await page.keyboard.press("ControlOrMeta+K");
      const palette = page.getByRole("dialog", { name: "Command palette" });
      await palette.getByRole("combobox").fill("New cloud bot");
      await expect(palette.getByRole("option", { name: "New cloud bot", exact: true })).toHaveCount(0);
      await page.keyboard.press("Escape");
      expect(fake.requests.filter((request) => request.path !== "/api/cloud-agents/capabilities")).toEqual([]);
    });
  });
}

test("Crew: New cloud bot from the + menu joins the roster with a cloud mark and opens the cloud chat", async () => {
  await withCloud({ variant: "crew" }, async ({ page, cloud }) => {
    await starterCrew(page);
    await newFromMenu(page, "New cloud bot…");
    const dialog = page.getByRole("dialog", { name: "New cloud bot" });
    await expect(dialog.getByRole("button", { name: "Model: Claude Fable 5.1" })).toBeVisible();
    await dialog.getByLabel("Name").fill("Night owl");
    await dialog.getByLabel("What it should do").fill("Watch the overnight queue.");
    await dialog.getByRole("button", { name: "Create" }).click();
    await expect(dialog).toHaveCount(0);
    await expect(chat(page).getByTestId("cloud-empty")).toContainText("Night owl");
    const row = botRow(page, "Night owl");
    await expect(row).toBeVisible();
    await expect(cloudMark(row, "Sleeping")).toHaveCount(1);
    expect(cloud.calls("POST", "/api/cloud-agents").map((call) => call.body)).toEqual([{ name: "Night owl", model: "claude-fable-5.1", instructions: "Watch the overnight queue." }]);
    // The roster bot is linked to the agent and carries its instructions as personality.
    const agentId = agentNamed(cloud, "Night owl").agentId;
    const bot = (await roster(page)).bots.find((entry) => entry.name === "Night owl")!;
    expect(bot.extensions?.cloud).toEqual({ agentId });
    expect(bot.personality).toBe("Watch the overnight queue.");

    await sendCloud(page, "hello crew");
    await expect(chat(page).getByText("Done: hello crew")).toBeVisible({ timeout: 15_000 });
    // Another bot opens its local chat; the cloud bot opens the cloud chat again.
    await botRow(page, "Orin").click();
    await expect(chat(page)).toHaveCount(0);
    await row.click();
    await expect(chat(page).getByText("Done: hello crew")).toBeVisible();
  });
});

test("Crew: New cloud bot from the command palette", async () => {
  await withCloud({ variant: "crew" }, async ({ page, cloud }) => {
    await starterCrew(page);
    await capabilitiesRead(cloud);
    await runPaletteCommand(page, "New cloud bot");
    const dialog = page.getByRole("dialog", { name: "New cloud bot" });
    await dialog.getByLabel("Name").fill("Pager");
    await dialog.getByRole("radio", { name: "Always on" }).click();
    await dialog.getByRole("button", { name: "Create" }).click();
    await expect(chat(page).getByTestId("cloud-empty")).toContainText("Pager");
    // Kept on once its machine runs: the first message starts it.
    await expect(cloudMark(botRow(page, "Pager"), "Sleeping")).toHaveCount(1);
    await sendCloud(page, "go");
    await expect(chat(page).getByText("Done: go")).toBeVisible({ timeout: 15_000 });
    await expect(cloudMark(botRow(page, "Pager"), "Kept on")).toHaveCount(1);
    expect(cloud.calls("POST", "/api/cloud-agents").at(-1)!.body).toEqual({ name: "Pager", model: "claude-fable-5.1", keepOn: true });
  });
});

test("Crew: Make a cloud agent on the first-run start screen makes a cloud bot and opens its chat", async () => {
  await withCloud({ variant: "crew", firstRun: true }, async ({ page, cloud }) => {
    const start = page.getByRole("dialog", { name: "How do you want to start?" });
    await expect(start).toBeVisible();
    await start.getByRole("button", { name: /Make a cloud agent/ }).click();
    await expect(start).toHaveCount(0);
    const dialog = page.getByRole("dialog", { name: "New cloud bot" });
    await dialog.getByLabel("Name").fill("Scout");
    await dialog.getByRole("button", { name: "Create" }).click();
    await expect(chat(page).getByTestId("cloud-empty")).toContainText("Scout");
    await expect(cloudMark(botRow(page, "Scout"), "Sleeping")).toHaveCount(1);
    expect(cloud.agents().map((agent) => agent.name)).toEqual(["Scout"]);
    await sendCloud(page, "first steps");
    await expect(chat(page).getByText("Done: first steps")).toBeVisible({ timeout: 15_000 });
  });
});

test("Crew: Move to cloud carries a bot's name, persona and recent conversation, and the bot then opens the cloud chat", async () => {
  await withCloud({ variant: "crew" }, async ({ page, cloud, gateway }) => {
    await starterCrew(page);
    await localBot(page, "Juniper");
    // A local conversation first, so there is context to carry.
    await botRow(page, "Juniper").click();
    gateway.script([{ text: "The launch is on Friday." }]);
    const local = page.getByRole("textbox", { name: "Message" });
    await local.fill("When is the launch?");
    await local.press("Enter");
    await expect(page.getByText("The launch is on Friday.")).toBeVisible({ timeout: 15_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0, { timeout: 15_000 });
    const before = (await roster(page)).bots.find((entry) => entry.name === "Juniper")!;

    const more = await moreMenuOf(page, "Juniper");
    await more.getByRole("menuitem", { name: "Move to cloud…" }).click();
    const dialog = page.getByRole("dialog", { name: "Move Juniper to the cloud" });
    await expect(dialog.getByLabel("Name")).toHaveValue("Juniper");
    const persona = "Analyst\n\nYou read the numbers and say what changed.";
    await expect(dialog.getByLabel("What it should do")).toHaveValue(persona);
    // The bot's local model cannot run in the cloud: the recommended one is preset.
    await expect(dialog.getByRole("button", { name: "Model: Claude Fable 5.1" })).toBeVisible();
    await dialog.getByRole("button", { name: "Move to cloud" }).click();
    await expect(dialog).toHaveCount(0);

    const created = cloud.calls("POST", "/api/cloud-agents").at(-1)!.body as Record<string, unknown>;
    expect(created).toMatchObject({ name: "Juniper", model: "claude-fable-5.1", instructions: persona });
    const agentId = agentNamed(cloud, "Juniper").agentId;
    const first = cloud.calls("POST", `/api/cloud-agents/${agentId}/runs`).map((call) => (call.body as { prompt: string }).prompt);
    expect(first).toHaveLength(1);
    expect(first[0]).toContain("Context from Juniper's recent conversation (moved to the cloud), for reference:");
    expect(first[0]).toContain("Me: When is the launch?");
    expect(first[0]).toContain("Juniper: The launch is on Friday.");

    // The bot keeps its row (same id), now a cloud bot, and opens the cloud chat with the carried turn.
    const after = (await roster(page)).bots.filter((entry) => entry.name === "Juniper");
    expect(after.map((entry) => entry.id)).toEqual([before.id]);
    expect(after[0]!.extensions?.cloud).toEqual({ agentId });
    await expect(chat(page).getByText(/^Done: Context from Juniper's recent conversation/)).toBeVisible({ timeout: 15_000 });
    await expect(botRow(page, "Juniper").locator('[role=img][aria-label^="Cloud session, "]')).toHaveCount(1);
    // Move to cloud is not offered again for a bot already in the cloud.
    await moreMenuOf(page, "Juniper");
    await expect(page.getByRole("menuitem", { name: "Move to cloud…" })).toHaveCount(0);
    await page.keyboard.press("Escape");
    await page.keyboard.press("Escape");
    await composerBox(page).fill("Anything new?");
    await composerBox(page).press("Enter");
    await expect(chat(page).getByText("Done: Anything new?")).toBeVisible({ timeout: 15_000 });
  });
});

test("Crew: Move to cloud refuses a bot in a channel and makes nothing", async () => {
  await withCloud({ variant: "crew" }, async ({ page, cloud }) => {
    await starterCrew(page);
    await capabilitiesRead(cloud);
    const more = await moreMenuOf(page, "Nova");
    await more.getByRole("menuitem", { name: "Move to cloud…" }).click();
    await expect(page.getByRole("alert").filter({ hasText: "Nova is in a channel." })).toHaveText(/Nova is in a channel\. Take it out of its channels before moving it to the cloud\./);
    await expect(page.getByRole("dialog", { name: "Move Nova to the cloud" })).toHaveCount(0);
    expect(cloud.calls("POST", "/api/cloud-agents")).toEqual([]);
    expect((await roster(page)).bots.find((entry) => entry.name === "Nova")!.extensions?.cloud).toBeUndefined();
  });
});
