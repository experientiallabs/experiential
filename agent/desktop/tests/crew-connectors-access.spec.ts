import { expect, test, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { MODELS, openWorkspaceEntry } from "./crew-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";
import { botId, launchAuto, sidebar, withAutoApp } from "./crew-auto-helpers.js";

test.setTimeout(180_000);

async function addFixture(page: Page): Promise<string> {
  await page.evaluate((command) => window.desktop.addCustomServer({ name: "Fixture", transport: "stdio", command: "node", args: [command] }, { enabled: true }), resolve("tests/fixtures/stdio-mcp-server.mjs"));
  const fixture = () => page.evaluate(async () => (await window.desktop.connectors()).find((row) => row.name === "Fixture" && row.connectionId)?.id ?? null);
  await expect.poll(fixture, { timeout: 60_000 }).toBeTruthy();
  return (await fixture())!;
}
async function serverRow(page: Page) {
  await openWorkspaceEntry(page, "Apps");
  await page.getByRole("region", { name: "Apps", exact: true }).getByRole("button", { name: "Connect an app…" }).click();
  return page.getByRole("tabpanel", { name: "Connectors" }).getByRole("list", { name: "Your MCP servers" }).getByRole("listitem").filter({ hasText: "Fixture" });
}

test("Crew connectors: a server's row says which bots use it and that it runs on this computer (GP-42)", async () => {
  await withAutoApp(async ({ page }) => {
    const id = await addFixture(page);
    let row = await serverRow(page);
    await expect(row).toContainText("Runs on this computer · No bot uses it yet");
    await page.keyboard.press("Escape");
    const nova = await botId(page, "Nova");
    await page.evaluate(([bot, server]) => window.desktop.crew.setConnectors(bot!, [server!]), [nova, id]);
    // A change made outside the window reaches it on its next read of the app state.
    await page.reload();
    await expect(sidebar(page).getByRole("button", { name: "Nova", exact: true })).toBeVisible();
    row = await serverRow(page);
    await expect(row).toContainText("Runs on this computer · Only for Nova");
  });
});

test("Crew connectors: copying a bot's access to an app gives two other bots its accounts and always-allowed tools (D-014)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const id = await addFixture(page);
    const nova = await botId(page, "Nova");
    await page.evaluate(([bot, server]) => window.desktop.crew.setConnectors(bot!, [server!]), [nova, id]);
    const echo = `mcp__${id.replace("-", "_")}__echo`;
    gateway.script([{ calls: [{ name: echo, arguments: { text: "hello" } }] }, { text: "Echoed once." }]);
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Echo hello");
    await input.press("Enter");
    const review = page.getByRole("region", { name: "Tool approval" });
    await review.getByRole("button", { name: "More ways to allow" }).click({ timeout: 30_000 });
    await page.getByRole("menuitem", { name: "Always allow for this bot" }).click();
    await expect(page.getByText("Echoed once.")).toBeVisible({ timeout: 30_000 });

    const roster = await page.evaluate(() => window.desktop.crew.roster());
    const [first, second] = roster.bots.filter((bot) => bot.id !== nova && !bot.hidden).slice(0, 2);
    await openBotSettings(page, "Connectors");
    await page.locator("aside.crew-settings").getByRole("button", { name: "Copy Fixture access to other bots" }).click();
    const dialog = page.getByRole("dialog", { name: "Copy Fixture access" });
    await expect(dialog.getByRole("button", { name: "Copy", exact: true })).toBeDisabled();
    await dialog.getByRole("checkbox", { name: first!.name }).check();
    await dialog.getByRole("checkbox", { name: second!.name }).check();
    await dialog.getByRole("button", { name: "Copy", exact: true }).click();
    const results = dialog.getByRole("list", { name: "Results" });
    await expect(results).toContainText(`Copied to ${first!.name}, with always-allowed tools: 1.`);
    await expect(results).toContainText(`Copied to ${second!.name}, with always-allowed tools: 1.`);
    await dialog.getByRole("button", { name: "Done" }).click();
    for (const bot of [first!, second!]) {
      const state = await page.evaluate((conversationId) => window.desktop.state().then((value) => value.conversations.find((entry) => entry.id === conversationId)?.connectors ?? []), bot.conversationId);
      expect(state.map((entry) => entry.id)).toContain(id);
      const grants = await page.evaluate((conversationId) => window.desktop.toolGrants({ conversationId }), bot.conversationId);
      expect(grants.map((grant) => grant.tool)).toEqual(["echo"]);
    }
  });
});

test("Crew connectors: a command server that no longer starts shows why in its row after a restart, before any chat uses it (GP-42)", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-health-"));
  const gateway = await startFakeGateway([], MODELS);
  try {
    let { app, page } = await launchAuto(root, gateway);
    await page.getByRole("button", { name: "Create this crew" }).click();
    await expect(sidebar(page).getByRole("button", { name: "Nova", exact: true })).toBeVisible();
    // Saved on without a test, as a server that worked once and was broken since.
    await page.evaluate(() => window.desktop.addCustomServer({ name: "Broken", transport: "stdio", command: "node", args: ["-e", "process.exit(3)"] }, { enabled: true }));
    await app.close();
    ({ app, page } = await launchAuto(root, gateway));
    await expect(sidebar(page).getByRole("button", { name: "Nova", exact: true })).toBeVisible();
    // The start-up check runs on its own shortly after launch.
    await expect.poll(async () => (await page.evaluate(() => window.desktop.connectors())).find((row) => row.name === "Broken")?.problem ?? "", { timeout: 60_000 }).toMatch(/^Doesn't start: /);
    await openWorkspaceEntry(page, "Apps");
    await page.getByRole("region", { name: "Apps", exact: true }).getByRole("button", { name: "Connect an app…" }).click();
    const row = page.getByRole("tabpanel", { name: "Connectors" }).getByRole("list", { name: "Your MCP servers" }).getByRole("listitem").filter({ hasText: "Broken" });
    await expect(row.getByRole("alert")).toContainText("Doesn't start:");
    expect(gateway.completions()).toHaveLength(0);
    await app.close();
  } finally { await gateway.close(); await rm(root, { recursive: true, force: true }).catch(() => {}); }
});
