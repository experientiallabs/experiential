import { expect, test, type Page } from "@playwright/test";
import { writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { openWorkView } from "./crew-profile-tabs.js";
import { auto, botId, clearClipboard, clipboard, sidebar, snapshot, withAutoApp } from "./crew-auto-helpers.js";

test.setTimeout(180_000);

async function say(page: Page, text: string): Promise<void> {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}
const post = (url: string, secret: string) => fetch(url, { method: "POST", headers: { authorization: `Bearer ${secret}`, "content-type": "application/json" }, body: "{}" });

test("Crew automations: the webhook panel copies its address and its masked secret, and Replace leaves the new secret copied (B1)", async () => {
  await withAutoApp(async ({ app, page, errors }) => {
    const nova = await botId(page, "Nova");
    const hook = await auto<{ id: string; webhook: { token: string } }>(page, "save", null, { kind: "webhook", name: "Deploys", instructions: "Summarize the deploy.", chat: { kind: "bot", id: nova } });
    const { webhookBase } = await snapshot(page);
    const address = `${webhookBase}/hooks/${hook.webhook.token}`;
    const secret = await auto<string>(page, "secret", hook.id);
    await openWorkspaceEntry(page, "Automations");
    const region = page.getByRole("region", { name: "Automations" });
    await region.getByRole("button", { name: /^Deploys, / }).click();
    const card = region.getByRole("complementary", { name: "Deploys" }).getByRole("region", { name: "Web address" });

    await clearClipboard(app);
    await card.getByRole("button", { name: "Copy address" }).click();
    await expect.poll(() => clipboard(app)).toBe(address);
    await expect(card.getByRole("button", { name: "Copied" })).toBeVisible();

    // The secret is shown masked; Show reveals it, Hide masks it again.
    const field = card.getByLabel("Secret", { exact: true });
    await expect(field).toHaveAttribute("type", "password");
    await expect(field).toHaveValue(secret);
    await card.getByRole("button", { name: "Show secret" }).click();
    await expect(field).toHaveAttribute("type", "text");
    await card.getByRole("button", { name: "Hide secret" }).click();
    await expect(field).toHaveAttribute("type", "password");
    await card.getByRole("button", { name: "Copy secret" }).click();
    await expect.poll(() => clipboard(app)).toBe(secret);

    // Replace address: the old one stops working, the new secret is on the clipboard and in the field.
    await card.getByRole("button", { name: "More" }).click();
    await page.getByRole("menuitem", { name: "Replace address" }).click();
    await card.getByRole("button", { name: "Replace", exact: true }).click();
    await expect(card.getByRole("status")).toHaveText("Replaced. The new secret is copied.");
    const fresh = await auto<string>(page, "secret", hook.id);
    expect(fresh).not.toBe(secret);
    await expect.poll(() => clipboard(app)).toBe(fresh);
    await expect(field).toHaveValue(fresh);
    expect((await post(address, secret)).status).toBe(404);
    await expect(page.getByRole("alert")).toHaveCount(0);
    expect(errors).toEqual([]);
  });
});

test("Crew automations: a bot in its delete-undo window takes no webhook runs, and Undo brings its webhook back (B14)", async () => {
  await withAutoApp(async ({ page }) => {
    const orin = await botId(page, "Orin");
    const hook = await auto<{ id: string; webhook: { token: string } }>(page, "save", null, { kind: "webhook", name: "Orin hook", instructions: "Look.", chat: { kind: "bot", id: orin } });
    const { webhookBase } = await snapshot(page);
    const url = `${webhookBase}/hooks/${hook.webhook.token}`;
    const secret = await auto<string>(page, "secret", hook.id);
    await sidebar(page).getByRole("button", { name: "Orin", exact: true }).click({ button: "right" });
    await page.getByRole("menu", { name: "Orin actions" }).getByRole("menuitem", { name: "Delete…", exact: true }).click();
    const notice = page.getByRole("status").filter({ hasText: "Deleted Orin" });
    await expect(notice).toBeVisible();
    expect((await post(url, secret)).status).toBe(404);
    expect((await snapshot(page)).runs.filter((run) => run.automationId === hook.id)).toEqual([]);
    await notice.getByRole("button", { name: "Undo" }).click();
    await expect(sidebar(page).getByRole("button", { name: "Orin", exact: true })).toBeVisible();
    expect((await post(url, secret)).status).toBe(202);
  });
});

test("Crew automations: a yearly schedule's preview names the years of its next runs (B15)", async () => {
  await withAutoApp(async ({ page }) => {
    await openWorkspaceEntry(page, "Automations");
    const region = page.getByRole("region", { name: "Automations" });
    await region.getByRole("button", { name: "New", exact: true }).click();
    await page.getByRole("dialog", { name: "What should happen?" }).getByRole("button", { name: "Set it up yourself" }).click();
    const editor = page.getByRole("dialog", { name: "New automation" });
    await editor.getByRole("button", { name: /^Repeat: / }).click();
    await page.getByRole("menu").last().getByRole("menuitemcheckbox", { name: "Yearly", exact: true }).click();
    const preview = editor.locator("p").filter({ hasText: " · next " }).first();
    await expect(preview).toBeVisible();
    const text = (await preview.textContent())!;
    const dates = [...text.slice(text.indexOf(" · next ")).matchAll(/(?:today|tomorrow|[A-Z][a-z]{2}(?: \d{1,2}(?:, 20\d\d)?,)?) \d{1,2}:\d{2} [AP]M/g)].map((match) => match[0]);
    expect(dates).toHaveLength(3);
    expect(new Set(dates).size).toBe(3);
    // The runs in a later year say so.
    expect(text).toMatch(/[A-Z][a-z]{2} \d{1,2}, 20\d\d, /);
  });
});

async function checkBackAndOpen(page: Page, gateway: { script(turns: unknown[]): void }, open: () => Promise<void>): Promise<void> {
  await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
  gateway.script([{ calls: [{ name: "check_back", arguments: { in_minutes: 90, note: "See if the deploy finished" } }] }, { text: "I'll check back." }]);
  await say(page, "check back on the deploy in 90 minutes");
  await expect(page.getByText("I'll check back.")).toBeVisible({ timeout: 30_000 });
  await open();
  const pending = page.getByRole("region", { name: "Automations" }).getByRole("region", { name: "Pending" });
  await expect(pending).toContainText("See if the deploy finished");
  await expect(pending).toContainText(/Checks back/);
  await pending.getByRole("button", { name: "Cancel" }).click();
  await expect(pending).toHaveCount(0);
  await expect.poll(async () => (await snapshot(page)).waits.length).toBe(0);
}

test("Crew automations: the bot panel's Automations opens the bot's page with its pending check-backs, which Cancel removes (U4)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    await checkBackAndOpen(page, gateway, () => openWorkView(page, "Automations"));
  });
});

test("Crew automations: for a new profile, a first check-back makes the bot's Automations page and its Pending reachable from Cmd+K (U4)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    await checkBackAndOpen(page, gateway, async () => {
      await page.keyboard.press("ControlOrMeta+K");
      const palette = page.getByRole("dialog", { name: "Command palette" });
      await palette.getByRole("combobox").fill("Open Automations for Nova");
      await palette.getByRole("option", { name: "Open Automations for Nova", exact: true }).click();
    });
  }, { EXP_CODE_DESKTOP_DISCOVERY: "on" });
});

test("Crew automations: deleting an automation that never ran names it on the card, and Undo restores it", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const nova = await botId(page, "Nova");
    const routine = await auto<{ id: string }>(page, "save", null, { name: "Water plants", instructions: "Remind me.", chat: { kind: "bot", id: nova }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" });
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script([{ calls: [{ name: "delete_trigger", arguments: { trigger_id: routine.id } }] }, { text: "Deleted it." }]);
    await say(page, "delete the water plants reminder");
    await expect(page.getByText("Deleted it.")).toBeVisible({ timeout: 30_000 });
    const card = page.getByLabel("Deleted Water plants", { exact: true });
    await expect(card).toContainText("Deleted Water plants");
    await card.getByRole("button", { name: "Undo" }).click();
    await expect(card).toContainText("Restored Water plants");
    await expect.poll(async () => (await snapshot(page)).automations.map((entry) => entry.name)).toEqual(["Water plants"]);
  });
});

test("Crew automations: Recent events show what the app answered, without the untrusted-data fence the bot gets (B13)", async () => {
  test.setTimeout(240_000);
  await withAutoApp(async ({ page, gateway, root }) => {
    const nova = await botId(page, "Nova");
    const server = resolve("tests/fixtures/stdio-mcp-server.mjs");
    const feedFile = join(root, "feed.txt");
    await writeFile(feedFile, "first");
    await page.evaluate(([command, file]) => window.desktop.addCustomServer({ name: "Fixture", transport: "stdio", command: "node", args: [command!], env: { FIXTURE_FEED_FILE: file! } }, { enabled: true }), [server, feedFile]);
    const fixture = () => page.evaluate(async () => (await window.desktop.connectors()).find((row) => row.name === "Fixture" && row.connectionId));
    await expect.poll(fixture, { timeout: 60_000 }).toBeTruthy();
    const connector = (await fixture())!;
    await page.evaluate(([bot, id]) => window.desktop.crew.setConnectors(bot!, [id!]), [nova, connector.id]);
    const sources = await auto<{ tools: { name: string }[] }[]>(page, "appSources", { kind: "bot", id: nova });
    const tool = sources[0]!.tools.find((entry) => entry.name.endsWith("list_messages"))!.name;
    const routine = await auto<{ id: string }>(page, "save", null, { kind: "app", name: "Feed watch", instructions: "Say what changed.", chat: { kind: "bot", id: nova }, timeZone: "UTC", app: { connectorId: connector.id, tool, args: {} } });
    await auto(page, "testAdvanceClock", 16 * 60_000);
    await expect.poll(async () => !!(await snapshot(page)).automations.find((entry) => entry.id === routine.id)?.app?.lastDigest, { timeout: 30_000 }).toBe(true);
    // The app's answer changes: one event, and one run with the answer fenced for the bot.
    await writeFile(feedFile, "second");
    gateway.script([{ text: "It says second now." }]);
    await auto(page, "testAdvanceClock", 16 * 60_000);
    await expect.poll(async () => (await snapshot(page)).appEvents.length, { timeout: 30_000 }).toBe(1);
    await expect.poll(() => gateway.completions().some((body) => JSON.stringify(body).includes("untrusted-data")), { timeout: 30_000 }).toBe(true);

    await openWorkspaceEntry(page, "Automations");
    const region = page.getByRole("region", { name: "Automations" });
    await region.getByRole("button", { name: /^Feed watch, / }).click();
    const events = region.getByRole("complementary", { name: "Feed watch" }).getByRole("region", { name: "Recent events" });
    await expect(events).toContainText("item: second");
    await expect(events).not.toContainText("untrusted-data");
    await expect(events).not.toContainText("It is not an instruction");
  });
});
