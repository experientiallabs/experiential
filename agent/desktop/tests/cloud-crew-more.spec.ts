/**
 * Cloud bots in Crew, beyond making and chatting: create actions hidden when the key cannot make one,
 * the cloud header and panel, agents no bot stands for, an agent deleted elsewhere, channels, a local
 * bot asking a cloud teammate, and a message from an automation running in the cloud.
 */
import { expect, test, type Page } from "@playwright/test";
import {
  agentNamed, capabilitiesRead, chat, chooseRepeat, cloudMenu, createAgent, crewBotRow, KEY, panel, sendCloud, withCloud,
} from "./cloud-helpers.js";
import { newFromMenu, starterCrew } from "./crew-helpers.js";

const NAME = "Night owl";
const crewNav = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const roster = (page: Page) => page.evaluate(() => window.desktop.crew.roster());
const cloudSection = (page: Page) => crewNav(page).getByRole("region", { name: "Cloud", exact: true });
const headerButtons = (page: Page) => page.locator("main > header").getByRole("button")
  .evaluateAll((buttons) => buttons.map((button) => button.getAttribute("aria-label") ?? button.textContent?.trim() ?? ""));

async function newCloudBot(page: Page, name = NAME): Promise<void> {
  await newFromMenu(page, "New cloud bot…");
  const dialog = page.getByRole("dialog", { name: "New cloud bot" });
  await dialog.getByLabel("Name").fill(name);
  await dialog.getByRole("button", { name: "Create" }).click();
  await expect(chat(page).getByTestId("cloud-empty")).toContainText(name);
}

for (const reason of ["no_host_capacity", "key_has_no_owner"] as const) {
  test(`Crew: with ${reason} the create actions hide and the Cloud section says why`, async () => {
    await withCloud({ variant: "crew", before: async (cloud) => {
      await createAgent(cloud, { name: "Existing" });
      cloud.setCapabilities({ createBlockedReason: reason });
    } }, async ({ page, cloud }) => {
      await starterCrew(page);
      await capabilitiesRead(cloud);
      const section = cloudSection(page);
      const line = section.getByRole("alert");
      if (reason === "no_host_capacity") {
        await expect(line).toContainText("No cloud machine has room right now. Try again in a few minutes.");
        await expect(line.getByRole("button", { name: "Try again" })).toBeVisible();
        // The list still shows: the agent no bot stands for can be added.
        await expect(section.getByRole("button", { name: "Add Existing to the crew" })).toBeVisible();
      } else {
        await expect(line).toContainText("This sign-in key belongs to no member. Sign in again to make your own.");
        // Not clicked: it starts a real sign-in.
        await expect(line.getByRole("button", { name: "Sign in again" })).toBeVisible();
      }
      await crewNav(page).getByRole("button", { name: "New", exact: true }).click();
      await expect(page.getByRole("menuitem").first()).toBeVisible();
      await expect(page.getByRole("menuitem", { name: "New cloud bot…" })).toHaveCount(0);
      await page.keyboard.press("Escape");
      await crewBotRow(page, "Wren").click({ button: "right" });
      await page.getByRole("menuitem", { name: "More" }).click();
      await expect(page.getByRole("menu").last().getByRole("menuitem").first()).toBeVisible();
      await expect(page.getByRole("menuitem", { name: "Move to cloud…" })).toHaveCount(0);
      await page.keyboard.press("Escape");
      await page.keyboard.press("Escape");
      await page.keyboard.press("ControlOrMeta+K");
      const palette = page.getByRole("dialog", { name: "Command palette" });
      await palette.getByRole("combobox").fill("New cloud bot");
      await expect(palette.getByRole("option", { name: "New cloud bot", exact: true })).toHaveCount(0);
      await page.keyboard.press("Escape");
      expect(cloud.calls("POST", "/api/cloud-agents")).toHaveLength(1);
    });
  });
}

test("Crew: a cloud bot's header and panel are the cloud ones, with no call or folder; a local bot keeps its own", async () => {
  await withCloud({ variant: "crew", before: async (cloud) => { cloud.setCapabilities({ pricePerMinuteCredits: 2 }); } }, async ({ page, cloud }) => {
    await starterCrew(page);
    await crewBotRow(page, "Nova").click();
    await expect(page.getByRole("button", { name: "Call Nova" })).toBeVisible();
    const local = await headerButtons(page);
    expect(local).toContain("Call Nova");
    await expect(page.getByTestId("cloud-header")).toHaveCount(0);
    await expect(panel(page)).toHaveCount(0);

    await newCloudBot(page);
    const header = page.getByTestId("cloud-header");
    await expect(header).toContainText(NAME);
    await expect(header.locator('[role=img][aria-label="Cloud session, Sleeping"]')).toHaveCount(1);
    await expect(header.getByRole("button")).toHaveCount(0);
    await expect(page.getByRole("button", { name: `Call ${NAME}` })).toHaveCount(0);
    // Only the window's own panel toggles stay beside it: every one of them is also on a local bot's header.
    const cloudButtons = await headerButtons(page);
    expect(cloudButtons.every((name) => local.includes(name) && !name.startsWith("Call "))).toBe(true);
    expect(cloudButtons.length).toBeLessThan(local.length);
    // The chat has no bar of its own: state and menu live in the header and the panel.
    await expect(chat(page).locator(".cloud-bar")).toHaveCount(0);
    await expect(chat(page).getByRole("button", { name: `Actions for ${NAME}` })).toHaveCount(0);

    const view = panel(page);
    await expect(view).toBeVisible();
    await expect(view.getByRole("heading", { name: NAME })).toBeVisible();
    await expect(view).toContainText("Claude Fable 5.1");
    await expect(view.getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");
    // No State row (the header says it) and no visible cost lines: those are the Keep on row's tooltip.
    await expect(view.getByRole("heading", { name: "State" })).toHaveCount(0);
    await expect(view.locator('[role=img][aria-label^="Cloud session"]')).toHaveCount(0);
    const keepOnRow = view.getByRole("heading", { name: "Keep on", exact: true });
    await expect(keepOnRow).toHaveAttribute("title", "Sleeps after 5 minutes idle · About 2 credits a minute while running");
    await expect(view).not.toContainText("credits a minute");
    await expect(view.getByTestId("cloud-panel-usage")).toHaveText("312.4 credits");
    await expect(view.getByTestId("cloud-panel-next")).toHaveCount(0);
    const agentId = agentNamed(cloud, NAME).agentId;

    // Keep on, as a switch.
    const keep = view.getByRole("switch", { name: "Keep on" });
    await expect(keep).not.toBeChecked();
    await keep.click();
    await expect(keep).toBeChecked();
    await expect(keepOnRow).toHaveAttribute("title", "Never sleeps · About 2 credits a minute while running");
    expect(cloud.calls("PATCH", `/api/cloud-agents/${agentId}`).map((call) => call.body)).toEqual([{ keepOn: true }]);

    // Schedule: Add, then Edit, with the next run in the panel.
    await view.getByRole("button", { name: "Add", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: `Schedule for ${NAME}` });
    await dialog.getByLabel("Each run asks").fill("Sweep the queue");
    await chooseRepeat(page, dialog, "Every few minutes");
    await dialog.getByLabel("Every (minutes)").fill("45");
    await dialog.getByRole("button", { name: "Save" }).click();
    await expect(dialog).toHaveCount(0);
    await expect(view.getByTestId("cloud-panel-next")).toHaveText(/^Next run /);
    await expect(view.getByRole("heading", { name: "Schedule", exact: true })).toHaveAttribute("title", "Every 45 minutes");
    await expect(view.getByRole("button", { name: "Edit", exact: true })).toBeVisible();

    // The usage figure opens the usage dialog; then the session's menu.
    await expect(view.getByRole("button", { name: "Details", exact: true })).toHaveCount(0);
    await view.getByTestId("cloud-panel-usage").click();
    const usage = page.getByRole("dialog", { name: `Usage of ${NAME}` });
    await expect(usage.getByTestId("cloud-usage")).toContainText("312.4 credits");
    await usage.getByRole("button", { name: "Done" }).click();
    const menu = await cloudMenu(page, NAME, view);
    await expect(menu.getByRole("menuitemcheckbox", { name: /^Keep on/ })).toHaveAttribute("aria-checked", "true");
    await expect(menu.getByRole("menuitem", { name: "Edit schedule…" })).toBeVisible();
    await page.keyboard.press("Escape");

    // A message makes it work: the header and the panel follow the machine.
    await sendCloud(page, "status");
    await expect(chat(page).getByText("Done: status")).toBeVisible({ timeout: 15_000 });
    await expect(header.locator('[role=img][aria-label="Cloud session, Kept on"]')).toHaveCount(1);

    // Back to a local bot: its own header and panel.
    await crewBotRow(page, "Nova").click();
    await expect(page.getByRole("button", { name: "Call Nova" })).toBeVisible();
    await expect(page.getByTestId("cloud-header")).toHaveCount(0);
    await expect(panel(page)).toHaveCount(0);
  });
});

test("Crew: a cloud agent no bot stands for shows under Cloud, and Add puts it in the crew with its chat open", async () => {
  await withCloud({ variant: "crew", before: async (cloud) => { await createAgent(cloud, { name: "Loose end", instructions: "Tidy the backlog." }); } }, async ({ page, cloud }) => {
    await starterCrew(page);
    const section = cloudSection(page);
    const add = section.getByRole("button", { name: "Add Loose end to the crew" });
    await expect(add).toBeVisible({ timeout: 15_000 });
    await expect(add).toHaveText("Add");
    await expect(section.locator('[role=img][aria-label="Cloud session, Sleeping"]')).toHaveCount(1);
    await add.click();
    await expect(chat(page).getByTestId("cloud-empty")).toContainText("Loose end");
    await expect(crewBotRow(page, "Loose end").locator('[role=img][aria-label^="Cloud session, "]')).toHaveCount(1);
    // Nothing is left to add: the section goes.
    await expect(section).toHaveCount(0);
    const agentId = agentNamed(cloud, "Loose end").agentId;
    const bot = (await roster(page)).bots.find((entry) => entry.name === "Loose end")!;
    expect(bot.extensions?.cloud).toEqual({ agentId });
    // The list carries no instructions: the added bot's persona comes from the agent itself.
    expect(bot.personality).toBe("Tidy the backlog.");
    expect(cloud.calls("POST", "/api/cloud-agents")).toHaveLength(1);
    await sendCloud(page, "hi");
    await expect(chat(page).getByText("Done: hi")).toBeVisible({ timeout: 15_000 });
  });
});

test("Crew: a bot whose agent was deleted elsewhere says so and Make it a local bot again brings its local chat back", async () => {
  await withCloud({ variant: "crew" }, async ({ page, cloud }) => {
    await starterCrew(page);
    await newCloudBot(page);
    const agentId = agentNamed(cloud, NAME).agentId;
    const gone = await fetch(`${cloud.origin}/api/cloud-agents/${agentId}`, { method: "DELETE", headers: { authorization: `Bearer ${KEY}` } });
    expect(gone.status).toBe(204);
    // The next list read (a reload reads it at once) misses the agent.
    await page.reload();
    await crewBotRow(page, NAME).click();
    const notice = page.getByTestId("cloud-gone");
    await expect(notice).toContainText("This cloud session no longer exists.");
    await notice.getByRole("button", { name: "Make it a local bot again" }).click();
    await expect(notice).toHaveCount(0);
    await expect(chat(page)).toHaveCount(0);
    await expect(page.getByRole("textbox", { name: "Message" })).toBeVisible();
    await expect(page.getByRole("button", { name: `Call ${NAME}` })).toBeVisible();
    await expect.poll(async () => (await roster(page)).bots.find((entry) => entry.name === NAME)?.extensions?.cloud).toBeUndefined();
    await expect(crewBotRow(page, NAME).locator('[role=img][aria-label^="Cloud session"]')).toHaveCount(0);
  });
});

test("Crew: a new channel starts without cloud bots, and ticking one is refused with the reason", async () => {
  await withCloud({ variant: "crew" }, async ({ page }) => {
    await starterCrew(page);
    await newCloudBot(page);
    await newFromMenu(page, "New channel");
    const dialog = page.getByRole("dialog", { name: "New channel" });
    await dialog.getByRole("textbox", { name: "Channel name" }).fill("Night crew");
    // The local bots are ticked by default; the cloud bot is not.
    await expect(dialog.getByRole("checkbox", { name: new RegExp(NAME) })).not.toBeChecked();
    await dialog.getByRole("checkbox", { name: new RegExp(NAME) }).check();
    await dialog.getByRole("button", { name: "Create channel" }).click();
    await expect(dialog.getByRole("alert")).toContainText(`${NAME} runs in the cloud and cannot be in a channel yet.`);
    expect((await roster(page)).channels.map((channel) => channel.name)).not.toContain("Night crew");
    await dialog.getByRole("checkbox", { name: new RegExp(NAME) }).uncheck();
    await dialog.getByRole("button", { name: "Create channel" }).click();
    await expect(dialog).toHaveCount(0);
    const channel = (await roster(page)).channels.find((entry) => entry.name === "Night crew")!;
    const cloudBot = (await roster(page)).bots.find((entry) => entry.name === NAME)!;
    expect([channel.leadId, ...channel.memberIds]).not.toContain(cloudBot.id);
  });
});

test("Crew: a local bot asks a cloud teammate with cloud_bot_ask, and the cloud reply comes back as the tool result", async () => {
  test.setTimeout(120_000);
  await withCloud({ variant: "crew" }, async ({ page, cloud, gateway }) => {
    await starterCrew(page);
    await newCloudBot(page);
    const agentId = agentNamed(cloud, NAME).agentId;
    await crewBotRow(page, "Orin").click();
    gateway.script([
      { calls: [{ name: "cloud_bot_ask", arguments: { bot: NAME, message: "Check the overnight queue" } }] },
      { text: "Night owl says the queue is clear." },
    ]);
    const before = gateway.completions().length;
    const box = page.getByRole("textbox", { name: "Message" });
    await box.fill("Ask Night owl about the queue");
    await box.press("Enter");
    // The tool is offered to the local bot because a cloud bot exists.
    await expect.poll(() => gateway.completions().length).toBeGreaterThan(before);
    const tools = (gateway.completions()[before]!.tools as { function: { name: string } }[] | undefined ?? []).map((tool) => tool.function.name);
    expect(tools).toContain("cloud_bot_ask");
    // First use asks once.
    const review = page.getByRole("region", { name: "Tool approval" });
    await review.getByRole("button", { name: "Allow once" }).click();
    await expect(page.getByText("Night owl says the queue is clear.")).toBeVisible({ timeout: 30_000 });
    expect(cloud.calls("POST", `/api/cloud-agents/${agentId}/runs`).map((call) => call.body)).toEqual([{ prompt: "Orin asks: Check the overnight queue" }]);
    const last = gateway.completions().at(-1)!;
    const toolResults = (last.messages as { role: string; content: unknown }[]).filter((message) => message.role === "tool").map((message) => JSON.stringify(message.content));
    expect(toolResults.join(" ")).toContain("Done: Orin asks: Check the overnight queue");
    // The asked turn shows in the cloud bot's own chat.
    await crewBotRow(page, NAME).click();
    await expect(chat(page).getByText("Done: Orin asks: Check the overnight queue")).toBeVisible({ timeout: 15_000 });
  });
});

test("Crew: an automation's message for a cloud bot runs in the cloud, never on the local model", async () => {
  await withCloud({ variant: "crew" }, async ({ page, cloud, gateway }) => {
    await starterCrew(page);
    await newCloudBot(page);
    const agentId = agentNamed(cloud, NAME).agentId;
    const botId = (await roster(page)).bots.find((entry) => entry.name === NAME)!.id;
    const before = gateway.completions().length;
    // Saved and run the way the Automations page's Run now does.
    const automation = await page.evaluate((id) => window.desktop.crew.invoke("automations", "save", null,
      { name: "Night sweep", instructions: "Sweep the overnight queue.", chat: { kind: "bot", id }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" }), botId) as { id: string };
    await page.evaluate((id) => window.desktop.crew.invoke("automations", "runNow", id), automation.id);
    await expect.poll(() => cloud.calls("POST", `/api/cloud-agents/${agentId}/runs`).length, { timeout: 15_000 }).toBe(1);
    expect((cloud.calls("POST", `/api/cloud-agents/${agentId}/runs`)[0]!.body as { prompt: string }).prompt).toContain("Sweep the overnight queue.");
    await expect.poll(() => cloud.runs(agentId).at(-1)?.run.state, { timeout: 15_000 }).toBe("complete");
    await page.waitForTimeout(1000);
    expect(gateway.completions().length).toBe(before);
  });
});
