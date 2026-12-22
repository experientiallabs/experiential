import { _electron as electron, expect, test, type ElectronApplication, type Locator, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { launchCrew, MODELS, newFromMenu, starterCrew } from "./crew-helpers.js";

const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const row = (page: Page, name: string) => sidebar(page).getByRole("button", { name, exact: true });
const groups = (page: Page) => sidebar(page).getByRole("group", { name: "Departments" });
const head = (page: Page, name: string) => groups(page).getByRole("button", { name: new RegExp(`^${name}, `) });
/**
 * Drags like a person: press, move a little (the drag starts and the pinned-faces strip opens above the
 * list, shifting rows), then aim at where the target is now and release.
 */
async function drag(page: Page, source: Locator, target: Locator, y?: number): Promise<void> {
  const from = (await source.boundingBox())!;
  await page.mouse.move(from.x + 40, from.y + from.height / 2);
  await page.mouse.down();
  await page.mouse.move(from.x + 44, from.y + from.height / 2 + 6, { steps: 4 });
  await page.waitForTimeout(100);
  const to = (await target.boundingBox())!;
  await page.mouse.move(to.x + 40, to.y + (y ?? to.height / 2), { steps: 6 });
  await page.mouse.up();
}
/** The department each bot belongs to, from the host. */
const placed = (page: Page) => page.evaluate(async () => {
  const api = window.desktop.crew as unknown as { invoke(feature: string, name: string, ...args: unknown[]): Promise<unknown> };
  const list = await api.invoke("departments", "list") as { name: string; botIds: string[] }[];
  const bots = (await window.desktop.crew.roster()).bots;
  return Object.fromEntries(list.map((entry) => [entry.name, entry.botIds.map((id) => bots.find((bot) => bot.id === id)?.name)]));
});
const order = (page: Page) => page.evaluate(async () => {
  const api = window.desktop.crew as unknown as { invoke(feature: string, name: string, ...args: unknown[]): Promise<unknown> };
  return (await api.invoke("departments", "list") as { name: string }[]).map((entry) => entry.name);
});

test("Crew departments by drag: a bot on a bot starts one, header + and inline rename, any color, into a department, reorder", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-dept-drag-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway, (next) => expect(next.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(page);

    // Orin dropped on the middle of Nova (no departments yet): a new department with both, its name field open.
    await drag(page, row(page, "Orin"), row(page, "Nova"));
    const field = groups(page).getByRole("textbox", { name: "Department name" });
    await expect(field).toBeFocused();
    await expect(field).toHaveValue("New department");
    await field.fill("Core");
    await field.press("Enter");
    await expect(head(page, "Core")).toBeVisible();
    await expect.poll(() => placed(page)).toEqual({ Core: ["Nova", "Orin"] });

    // A color from the whole palette shows as the header's dot, not only on the map.
    await groups(page).getByRole("button", { name: "Actions for Core" }).click();
    await page.getByRole("menuitem", { name: "Color" }).click();
    await page.getByRole("menuitemcheckbox", { name: "Blue" }).click();
    await expect(sidebar(page).locator('.crew-dept-dot[data-color="blue"]')).toBeVisible();
    await groups(page).getByRole("button", { name: "Actions for Core" }).click();
    await page.getByRole("menuitem", { name: "Color" }).click();
    await page.getByRole("menuitemcheckbox", { name: "Indigo" }).click();
    await expect(sidebar(page).locator('.crew-dept-dot[data-color="indigo"]')).toBeVisible();

    // The header's + opens the department's bots.
    await head(page, "Core").hover();
    await groups(page).getByRole("button", { name: "Add or remove bots in Core" }).click();
    await expect(page.getByRole("dialog")).toBeVisible();
    await page.keyboard.press("Escape");

    // Rename in place from the menu, and with F2.
    await groups(page).getByRole("button", { name: "Actions for Core" }).click();
    await page.getByRole("menuitem", { name: "Rename" }).click();
    await expect(field).toBeFocused();
    await field.fill("Core team");
    await field.press("Enter");
    await expect(head(page, "Core team")).toBeVisible();
    await head(page, "Core team").focus();
    await page.keyboard.press("F2");
    await expect(field).toBeFocused();
    await field.press("Escape");
    await expect(head(page, "Core team")).toBeVisible();

    // Wren dropped on another department's header: the map's confirm, then it belongs there.
    await newFromMenu(page, "New department");
    const dialog = page.getByRole("dialog", { name: "Create department" });
    await dialog.getByRole("textbox", { name: "Department name" }).fill("Research");
    await dialog.getByRole("button", { name: "Create department" }).click();
    await expect(head(page, "Research")).toBeVisible();
    await drag(page, row(page, "Wren"), head(page, "Research"));
    const confirm = page.getByRole("alertdialog", { name: /Move Wren to Research/ });
    await confirm.getByRole("button", { name: "Move bot" }).click();
    await expect.poll(() => placed(page)).toEqual({ "Core team": ["Nova", "Orin"], Research: ["Wren"] });

    // Orin dropped on Wren (another department's bot): into Research after the confirm.
    await drag(page, row(page, "Orin"), row(page, "Wren"));
    await page.getByRole("alertdialog", { name: /Move Orin to Research/ }).getByRole("button", { name: "Move bot" }).click();
    await expect.poll(() => placed(page)).toEqual({ "Core team": ["Nova"], Research: ["Wren", "Orin"] });

    // Drag Research's header above Core team's: the order is saved.
    await drag(page, head(page, "Research"), head(page, "Core team"), 4);
    await expect.poll(() => order(page)).toEqual(["Research", "Core team"]);
    expect(errors).toEqual([]);

    await app.close(); app = undefined;
    ({ app, page } = await launchCrew(root, gateway, (next) => expect(head(next, "Research")).toBeVisible()));
    expect(await order(page)).toEqual(["Research", "Core team"]);
    expect(await placed(page)).toEqual({ "Core team": ["Nova"], Research: ["Wren", "Orin"] });
    await expect(groups(page).locator('[data-department]').first()).toHaveAccessibleName(/^Research, /);
    await expect(sidebar(page).locator('.crew-dept-dot[data-color="indigo"]')).toBeVisible();
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});

/** Crew as a new person meets it (discovery on): a drop still starts a department. */
async function launchFresh(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
    PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_DISCOVERY: "on" } });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}

test("Crew departments by drag: a new profile starts a department by dropping one bot on another", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-dept-drag-new-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchFresh(root, gateway));
    for (const name of ["Ada", "Bo"]) await page.evaluate(async (name) => { await window.desktop.crew.saveBot(null, { name, role: "Planner", personality: "", model: "experiential-large", color: "green" }); }, name);
    await page.reload();
    await expect(row(page, "Bo")).toBeVisible();
    await drag(page, row(page, "Bo"), row(page, "Ada"));
    const field = groups(page).getByRole("textbox", { name: "Department name" });
    await expect(field).toBeFocused();
    await field.fill("Pair");
    await field.press("Enter");
    await expect(head(page, "Pair")).toBeVisible();
    await expect.poll(() => placed(page)).toEqual({ Pair: ["Ada", "Bo"] });
  } finally {
    await app?.close();
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
