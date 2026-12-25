import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, newFromMenu, runPaletteCommand, starterCrew } from "./crew-helpers.js";

/** Deleting and stopping bots safely: a working bot is not deleted, Delete all archived bots, Stop all work. */
test.describe.configure({ timeout: 240_000 });

const sidebarOf = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const anyRow = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name: new RegExp(`^${name}(,|$)`) }).first();
const roster = (page: Page) => page.evaluate(() => window.desktop.crew.roster());
const active = (page: Page) => page.evaluate(async () => (await window.desktop.state()).active.length);
async function rowMenu(page: Page, name: string, path: string[]) {
  await anyRow(page, name).click({ button: "right" });
  for (const item of path) await page.getByRole("menuitem", { name: item, exact: true }).click();
}
/** Starts a slow turn for each named bot (setup through the host). */
async function busy(page: Page, gateway: FakeGateway, names: string[]) {
  gateway.script(names.map(() => ({ text: "Slow answer.", delayMs: 20_000 })));
  await page.evaluate(async (names) => {
    const bots = (await window.desktop.crew.roster()).bots;
    for (const name of names) await window.desktop.crew.send({ kind: "bot", id: bots.find((bot) => bot.name === name)!.id }, "take your time");
  }, names);
  await expect.poll(() => active(page)).toBe(names.length);
}

async function withCrew(body: (context: { app: ElectronApplication; page: Page; gateway: FakeGateway; errors: string[] }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-stop-delete-"));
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

test("Crew stop and delete: a working bot is not deleted (Archive instead), and Delete all removes archived bots with one confirmation", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    const ids = (await roster(page)).bots.filter((bot) => bot.name !== "Nova").map((bot) => bot.id);
    await busy(page, gateway, ["Wren"]);
    await rowMenu(page, "Wren", ["Delete…"]);
    const notice = page.getByRole("status").filter({ hasText: "Wren is working. Stop its work first, or archive it instead." });
    await expect(notice).toBeVisible();
    expect((await roster(page)).bots.some((bot) => bot.name === "Wren")).toBe(true);
    // Archive instead takes it off the list (its work stops with the archive).
    await notice.getByRole("button", { name: "Archive instead" }).click();
    await expect(anyRow(page, "Wren")).toHaveCount(0);
    // Its work stops the way every stop does: the runner is asked first and signalled after the 8 s grace.
    await expect.poll(() => active(page), { timeout: 20_000 }).toBe(0);

    // A second archived bot, then Delete all from Archived bots: one confirmation, and both are gone.
    await rowMenu(page, "Orin", ["More", "Archive"]);
    await expect(anyRow(page, "Orin")).toHaveCount(0);
    await newFromMenu(page, "Archived bots (2)");
    const dialog = page.getByRole("dialog", { name: "Archived bots" });
    await dialog.getByRole("button", { name: "Delete all" }).click();
    const confirm = page.getByRole("alertdialog", { name: "Delete 2 archived bots?" });
    await confirm.getByRole("button", { name: "Delete all" }).click();
    await expect(page.getByRole("status").filter({ hasText: "Deleted 2 bots" })).toBeVisible();
    await expect.poll(async () => (await roster(page)).bots.map((bot) => bot.name)).toEqual(["Nova"]);
    // After the undo window the two are not restorable any more.
    await page.waitForTimeout(6_500);
    expect(await page.evaluate(async (ids) => Promise.all(ids.map((id) => window.desktop.crew.restoreBot(id))), ids)).toEqual([false, false]);
    expect(errors).toEqual([]);
  });
});

test("Crew stop and delete: Stop all work stops every bot without pausing it or dropping waiting messages", async () => {
  await withCrew(async ({ app, page, gateway, errors }) => {
    await busy(page, gateway, ["Nova", "Orin"]);
    // A message waiting behind Nova's work stays through the stop.
    await page.evaluate(async () => { const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!; await window.desktop.crew.send({ kind: "bot", id: nova.id }, "after that"); });
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.queue())).length).toBe(1);
    await runPaletteCommand(page, "Stop all work");
    // Stop all work signals each runner after a short grace, even one waiting on a model that sends nothing.
    await expect.poll(() => active(page), { timeout: 3_500 }).toBe(0);
    await expect(anyRow(page, "Nova")).not.toHaveAccessibleName(/working/);
    expect((await roster(page)).bots.filter((bot) => bot.paused).map((bot) => bot.name)).toEqual([]);
    expect((await page.evaluate(() => window.desktop.crew.queue())).map((item) => item.prompt)).toEqual(["after that"]);
    // A new message runs (the waiting one goes first).
    gateway.script([{ text: "Waited one." }, { text: "Right away." }]);
    await anyRow(page, "Nova").click();
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("next");
    await input.press("Enter");
    await expect(page.getByRole("main").getByText("Right away.")).toBeVisible({ timeout: 30_000 });

    // Settings > Chat has the same Stop all work.
    await busy(page, gateway, ["Orin"]);
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await page.getByRole("tablist", { name: "Settings sections" }).getByRole("tab", { name: "Chat" }).click();
    await page.getByRole("button", { name: "Stop all work" }).click();
    await expect.poll(() => active(page), { timeout: 3_500 }).toBe(0);
    await expect(page.getByText("Stopped: 1")).toBeVisible();
    expect(errors).toEqual([]);
  });
});
