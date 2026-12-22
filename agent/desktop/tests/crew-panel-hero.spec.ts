import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";

/** The bot panel's hero: rename and role edited in place, the look picker on the face, the role in the chat header, and Close. */
test.describe.configure({ timeout: 180_000 });

const sidebarOf = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const anyRow = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name: new RegExp(`^${name}(,|$)`) }).first();

test("Crew panel hero: rename and role in place (Enter saves, Escape keeps), the face opens the look picker, the header names the role, Close hides the pane", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-hero-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(page);
    await anyRow(page, "Nova").click();
    const panel = page.getByRole("complementary", { name: "Nova panel" });
    // The chat header names the bot's role beside it.
    await expect(page.getByRole("main").getByRole("button", { name: /^Nova menu/ })).toContainText("Engineer");

    await panel.getByRole("button", { name: "Nova", exact: true }).click();
    const name = panel.getByRole("textbox", { name: "Rename Nova" });
    await name.fill("Nova Prime");
    await name.press("Enter");
    await expect(anyRow(page, "Nova Prime")).toBeVisible();
    // Escape leaves the name as it was.
    const hero = page.getByRole("complementary", { name: "Nova Prime panel" });
    await hero.getByRole("button", { name: "Nova Prime", exact: true }).click();
    await hero.getByRole("textbox", { name: "Rename Nova Prime" }).fill("Something else");
    await hero.getByRole("textbox", { name: "Rename Nova Prime" }).press("Escape");
    await expect(anyRow(page, "Nova Prime")).toBeVisible();
    await expect(anyRow(page, "Something else")).toHaveCount(0);

    // The role, the same way.
    await hero.getByRole("button", { name: "Edit Nova Prime's role" }).click();
    await hero.getByRole("textbox", { name: "Edit Nova Prime's role" }).fill("Architect");
    await hero.getByRole("textbox", { name: "Edit Nova Prime's role" }).press("Enter");
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.roster())).bots.find((bot) => bot.name === "Nova Prime")!.role).toBe("Architect");
    // A window shortcut still works from the field: Mod+L goes to the message box, and leaving the field keeps the text.
    await hero.getByRole("button", { name: "Edit Nova Prime's role" }).click();
    await hero.getByRole("textbox", { name: "Edit Nova Prime's role" }).fill("Lead architect");
    await page.keyboard.press("ControlOrMeta+L");
    await expect(page.getByRole("textbox", { name: "Message" })).toBeFocused();
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.roster())).bots.find((bot) => bot.name === "Nova Prime")!.role).toBe("Lead architect");

    // The face opens the look picker in place.
    await hero.getByRole("button", { name: "Edit Nova Prime's avatar" }).click();
    await expect(hero.getByRole("dialog", { name: "Avatar" })).toBeVisible();
    await page.keyboard.press("Escape");

    // Close folds the pane away.
    await hero.getByRole("button", { name: "Close", exact: true }).click();
    await expect(hero).toHaveCount(0);
    expect(errors).toEqual([]);
  } finally {
    await app?.close().catch(() => undefined);
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
