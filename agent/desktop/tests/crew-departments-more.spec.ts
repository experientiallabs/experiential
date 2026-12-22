import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, runPaletteCommand, starterCrew } from "./crew-helpers.js";

const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });

test("Crew departments: a face on the team map shows hand-offs without opening Edit, and memory buttons name their entry", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-departments-more-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    await page.setViewportSize({ width: 1500, height: 1000 });
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(page);
    await page.evaluate(async () => {
      const bots = Object.fromEntries((await window.desktop.crew.roster()).bots.map((bot) => [bot.name, bot.id]));
      await window.desktop.crew.invoke("departments", "create", "Research", [bots.Orin, bots.Wren]);
    });

    // B7: the face shows Orin's hand-offs; no settings or Edit dialog opens over the map.
    await runPaletteCommand(page, "Team map");
    const map = page.getByRole("dialog", { name: "Team map" });
    await map.getByRole("button", { name: "Show Orin's hand-offs" }).click();
    await page.waitForTimeout(500);
    await expect(page.locator("aside.crew-settings")).toHaveCount(0);
    await expect(page.locator("dialog[open]")).toHaveCount(0);
    await expect(page.getByRole("dialog", { name: /Orin/ })).toHaveCount(0);
    await expect(map).toBeVisible();
    await map.getByRole("button", { name: "Close team map" }).click();

    // N-716: each memory entry's Edit, Pin and Remove say which entry they act on.
    const departments = sidebar(page).getByRole("group", { name: "Departments" });
    await departments.getByRole("button", { name: "Actions for Research" }).click();
    await page.getByRole("menu").last().getByRole("menuitem", { name: "Department memory", exact: true }).click();
    const memory = page.getByRole("dialog", { name: "Research department memory" });
    const form = memory.getByRole("form", { name: "Add an entry" });
    await form.getByRole("textbox", { name: "Name" }).fill("Launch date");
    await form.getByRole("textbox", { name: "Detail" }).fill("The launch is on May 4.");
    await form.getByRole("button", { name: "Add", exact: true }).click();
    await expect(memory.getByRole("button", { name: "Edit Launch date", exact: true })).toBeVisible();
    await memory.getByRole("button", { name: "Pin Launch date", exact: true }).click();
    await expect(memory.getByRole("button", { name: "Unpin Launch date", exact: true })).toBeVisible();
    await memory.getByRole("button", { name: "Remove Launch date", exact: true }).click();
    await page.getByRole("alertdialog", { name: "Remove Launch date?" }).getByRole("button", { name: "Remove" }).click();
    await expect(memory.getByText("Launch date", { exact: true })).toHaveCount(0);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
