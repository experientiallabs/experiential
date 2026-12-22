import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";
import { openProfileTab } from "./crew-profile-tabs.js";

const divider = (page: Page) => page.getByRole("separator", { name: "Conversations" });
const width = async (page: Page) => Number(await divider(page).getAttribute("aria-valuenow"));
const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });

test("Crew layout: the sidebar keeps its width, turns into an icon column and back, caps and resets; a chat reopens on its panel tab", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-layout-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway, (p) => expect(p.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    await starterCrew(page);
    await page.setViewportSize({ width: 1400, height: 900 });

    // Drag the divider to 320 px; a relaunch opens it at 320.
    const box = (await divider(page).boundingBox())!;
    const x = box.x + box.width / 2, y = box.y + box.height / 2;
    await page.mouse.move(x, y); await page.mouse.down();
    await page.mouse.move(x + (320 - await width(page)), y, { steps: 6 }); await page.mouse.up();
    await expect.poll(() => width(page)).toBe(320);
    await app.close();
    ({ app, page } = await launchCrew(root, gateway, (p) => expect(sidebar(p)).toBeVisible()));
    await page.setViewportSize({ width: 1400, height: 900 });
    await expect.poll(() => width(page)).toBe(320);

    // Mod+\\: the icon column, names in tooltips; again: back at 320. Its search opens the palette.
    await page.keyboard.press("ControlOrMeta+Backslash");
    const nova = sidebar(page).getByRole("button", { name: "Nova", exact: true });
    await expect(nova).toHaveAttribute("title", "Nova");
    await expect(page.locator("aside.sidebar[data-icons]")).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("icon-column.png") });
    await sidebar(page).getByRole("button", { name: "Search" }).click();
    await expect(page.getByRole("dialog", { name: "Command palette" })).toBeVisible();
    await page.keyboard.press("Escape");
    await nova.click();
    await page.keyboard.press("ControlOrMeta+Backslash");
    await expect.poll(() => width(page)).toBe(320);

    // Home on the divider is the icon column too; dragging out of it brings the full sidebar back.
    await divider(page).focus();
    await page.keyboard.press("Home");
    await expect(page.locator("aside.sidebar[data-icons]")).toBeVisible();
    await page.keyboard.press("ArrowRight");
    await expect(page.locator("aside.sidebar[data-icons]")).toHaveCount(0);

    // End: the widest the sidebar goes; double-click: the default.
    await divider(page).focus();
    await page.keyboard.press("End");
    await expect.poll(() => width(page)).toBe(Number(await divider(page).getAttribute("aria-valuemax")));
    expect(await width(page)).toBeLessThanOrEqual(480);
    await divider(page).dblclick();
    await expect.poll(() => width(page)).toBe(240);

    // Settings, General: the same switch.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const settings = page.getByRole("dialog", { name: "Settings", exact: true });
    await settings.getByRole("radiogroup", { name: "Sidebar" }).getByRole("radio", { name: "Icons" }).click();
    await expect(page.locator("aside.sidebar[data-icons]")).toBeVisible();
    await settings.getByRole("radiogroup", { name: "Sidebar" }).getByRole("radio", { name: "Full" }).click();
    await page.keyboard.press("Escape");

    // Each chat reopens on the panel tab it had last.
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    await openProfileTab(page, "Threads");
    await sidebar(page).getByRole("button", { name: "Orin", exact: true }).click();
    await expect(page.locator(".crew-bp-tabs").getByRole("tab", { name: "Activity" })).toHaveAttribute("aria-selected", "true");
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    await expect(page.locator(".crew-bp-tabs").getByRole("tab", { name: "Threads" })).toHaveAttribute("aria-selected", "true");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
