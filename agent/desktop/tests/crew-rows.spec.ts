import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";

/**
 * What the sidebar says between visits: a row's last line and time, waiting on a teammate, a failed
 * turn's dot, the pin mark, folded sections that keep saying what goes on inside, and Needs you.
 */
test.describe.configure({ timeout: 240_000 });

const sidebarOf = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const row = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name, exact: true });
const anyRow = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name: new RegExp(`^${name}(,|$)`) }).first();
const input = (page: Page) => page.getByRole("textbox", { name: "Message" });
async function message(page: Page, text: string) { await input(page).fill(text); await input(page).press("Enter"); }
const idle = (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 60_000 }).toBe(0);

async function withCrew(body: (context: { app: ElectronApplication; page: Page; gateway: FakeGateway; errors: string[] }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-rows-"));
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

test("Crew rows: the last line and its time, waiting on a teammate, a failed turn's dot and the pin mark", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    // The reply is the row's line once the person is elsewhere, with a quiet time.
    await anyRow(page, "Nova").click();
    gateway.script([{ text: "Hi there, the plan is ready." }]);
    await message(page, "Hello");
    await expect(page.getByRole("main").getByText("Hi there, the plan is ready.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await anyRow(page, "Orin").click();
    const nova = row(page, "Nova");
    await expect(nova.locator(".crew-row-last")).toHaveAttribute("data-line", "Hi there, the plan is ready.");
    // Screen readers hear the last line as the row's description.
    await expect(nova).toHaveAccessibleDescription("Hi there, the plan is ready.");
    await expect(nova.locator(".crew-sb-time")).toHaveText("now");
    // Before any reply, a bot's row says who it is.
    await expect(row(page, "Wren")).toContainText("Writer");
    // The avatar names the bot's model on hover.
    await expect(nova.locator("[title^='Model: ']")).toHaveCount(1);

    // Handing work to a helper: the row reads waiting on a teammate, not working on it.
    gateway.script([{ calls: [{ name: "subagent", arguments: { tasks: [{ task: "Check the dates." }] } }] }, { text: "Dates checked.", delayMs: 6_000 }, { text: "All set." }]);
    await message(page, "Get a helper to check the dates");
    const approval = page.getByRole("region", { name: "Tool approval" });
    await approval.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(anyRow(page, "Orin")).toContainText("Waiting on a teammate", { timeout: 15_000 });
    await expect(page.getByRole("main").getByText("All set.")).toBeVisible({ timeout: 60_000 });
    await idle(page);

    // A turn that fails leaves a failed dot on the avatar.
    gateway.script(Array.from({ length: 8 }, () => ({ status: 500, error: "upstream exploded" })));
    await anyRow(page, "Wren").click();
    await message(page, "This will fail");
    await expect(row(page, "Wren").locator(".crew-avatar-status[data-state='failed']")).toBeVisible({ timeout: 60_000 });

    // Pinning shows a pin mark on the row.
    await anyRow(page, "Wren").click({ button: "right" });
    await page.getByRole("menuitem", { name: "Pin", exact: true }).click();
    await expect(row(page, "Wren").getByLabel("Pinned")).toBeVisible();
    expect(errors).toEqual([]);
  });
});

test("Crew rows: sections fold and keep saying what is going on, a queued chip opens them, and Needs you lists approvals", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    const bots = page.getByRole("region", { name: "Bots" });
    const heading = bots.getByRole("button", { name: /^Bots/ });
    await heading.click();
    await expect(heading).toHaveAttribute("aria-expanded", "false");
    await expect(row(page, "Nova")).toHaveCount(0);
    await page.reload();
    await expect(sidebarOf(page).getByRole("button", { name: /^Bots/ })).toHaveAttribute("aria-expanded", "false");
    await expect(row(page, "Nova")).toHaveCount(0);

    // A run while folded: the heading says so.
    gateway.script([{ text: "Slow answer.", delayMs: 6_000 }]);
    await page.evaluate(async () => { const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!; await window.desktop.crew.send({ kind: "bot", id: nova.id }, "take your time"); });
    await expect(sidebarOf(page).getByRole("button", { name: "Bots, 1 working" })).toBeVisible({ timeout: 15_000 });
    await idle(page);
    await expect(sidebarOf(page).getByRole("button", { name: "Bots, 1 unread" })).toBeVisible();

    // A message waiting at Orin's limit: the folded section offers "Queued · 1", which opens it.
    await page.evaluate(async () => { const orin = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Orin")!; await window.desktop.crew.patchBot(orin.id, { settings: { threadLimit: 1 } }); });
    const orinId = await page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Orin")!.id);
    gateway.script([{ text: "Orin busy.", delayMs: 10_000 }, { text: "Orin second." }]);
    await page.evaluate((id) => window.desktop.crew.send({ kind: "bot", id }, "first"), orinId);
    await expect(sidebarOf(page).getByRole("button", { name: /^Bots, 1 working/ })).toBeVisible({ timeout: 15_000 });
    const thread = await page.evaluate((id) => window.desktop.crew.newThread(id), orinId);
    await page.evaluate((chat) => window.desktop.crew.send(chat, "second"), thread);
    const chip = bots.getByRole("button", { name: "Queued · 1" });
    await expect(chip).toBeVisible({ timeout: 15_000 });
    await chip.click();
    await expect(anyRow(page, "Orin")).toBeVisible();
    await expect(sidebarOf(page).getByRole("button", { name: /^Bots/ })).toHaveAttribute("aria-expanded", "true");
    await idle(page);

    // Two bots wait for approvals: Needs you lists both; answering one takes it off.
    gateway.script([
      { calls: [{ name: "write", arguments: { path: "a.md", content: "a" } }] },
      { calls: [{ name: "write", arguments: { path: "b.md", content: "b" } }] },
      { text: "Wrote a." }, { text: "Wrote b." },
    ]);
    await page.evaluate(async () => {
      const roster = await window.desktop.crew.roster();
      for (const name of ["Nova", "Wren"]) await window.desktop.crew.send({ kind: "bot", id: roster.bots.find((bot) => bot.name === name)!.id }, `write ${name}`);
    });
    const needs = page.getByRole("region", { name: "Needs you" });
    await expect(needs.getByRole("button", { name: "Answer Nova" })).toBeVisible({ timeout: 30_000 });
    await expect(needs.getByRole("button", { name: "Answer Wren" })).toBeVisible({ timeout: 30_000 });
    await needs.getByRole("button", { name: "Answer Nova" }).click();
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow once" }).click();
    await expect(needs.getByRole("button", { name: "Answer Nova" })).toHaveCount(0, { timeout: 15_000 });
    await expect(needs.getByRole("button", { name: "Answer Wren" })).toBeVisible();
    expect(errors).toEqual([]);
  });
});
