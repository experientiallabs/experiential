import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const systemOf = (body: Record<string, unknown>) => {
  const content = (body.messages as { content: unknown }[])[0]?.content;
  return typeof content === "string" ? content : JSON.stringify(content);
};

async function launchCrew(root: string, gateway: FakeGateway, ready: (page: Page) => Promise<void>): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: [] } : { args: [resolve(".")] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await ready(page);
  return { app, page };
}

test("Crew departments: create, move bots, shared instructions, the team map and its composer", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-departments-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await expect(sidebar.getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
    await page.evaluate(async () => {
      const orin = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Orin")!;
      await window.desktop.crew.saveBot(orin.id, { name: orin.name, role: orin.role, personality: orin.personality, model: "experiential-small", color: orin.color });
    });

    // A department made with two existing bots, and an empty one.
    const departments = sidebar.getByRole("region", { name: "Departments" });
    await departments.getByRole("button", { name: "Create department" }).click();
    let dialog = page.getByRole("dialog", { name: "Create department" });
    await dialog.getByRole("textbox", { name: "Department name" }).fill("Research");
    await dialog.getByRole("checkbox", { name: "Orin" }).check();
    await dialog.getByRole("checkbox", { name: "Wren" }).check();
    await page.screenshot({ path: testInfo.outputPath("departments-create-light.png") });
    await dialog.getByRole("button", { name: "Create department" }).click();
    await expect(departments.getByRole("button", { name: /^Research, 2 bots/ })).toBeVisible();
    await departments.getByRole("button", { name: "Create department" }).click();
    dialog = page.getByRole("dialog", { name: "Create department" });
    await dialog.getByRole("textbox", { name: "Department name" }).fill("research");
    await dialog.getByRole("button", { name: "Create department" }).click();
    await expect(dialog.getByRole("alert")).toContainText("already exists");
    await dialog.getByRole("textbox", { name: "Department name" }).fill("Design");
    await dialog.getByRole("button", { name: "Create department" }).click();
    await expect(departments.getByRole("button", { name: /^Design, 0 bots/ })).toBeVisible();

    // The bot menu moves Nova into Design.
    await sidebar.getByRole("button", { name: "Nova actions" }).click();
    await page.getByRole("menuitem", { name: "Move to department…" }).click();
    dialog = page.getByRole("dialog", { name: "Move Nova to a department" });
    await dialog.getByRole("radio", { name: /Design/ }).check();
    await dialog.getByRole("button", { name: "Move bot" }).click();
    await expect(departments.getByRole("button", { name: /^Design, 1 bot/ })).toBeVisible();

    // Shared instructions reach the next turn of a member, with the Chief of Staff's role.
    await departments.getByRole("button", { name: "Actions for Research" }).click();
    await page.getByRole("menuitem", { name: "Shared instructions" }).click();
    dialog = page.getByRole("dialog", { name: "Research shared instructions" });
    await dialog.getByRole("textbox", { name: "Instructions" }).fill("Cite every source.");
    await expect(dialog).toContainText("18 / 24,000 bytes");
    await dialog.getByRole("button", { name: "Save shared instructions" }).click();
    await expect(dialog).toHaveCount(0);
    await sidebar.getByRole("button", { name: "Orin actions" }).click();
    await page.getByRole("menuitem", { name: "Make Chief of Staff" }).click();
    await expect(departments.getByText("Chief")).toBeVisible();
    await sidebar.getByRole("button", { name: "Orin", exact: true }).first().click();
    gateway.script([{ text: "On it." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("What do you do?");
    await input.press("Enter");
    await expect(page.getByText("On it.")).toBeVisible({ timeout: 30_000 });
    const direct = gateway.completions().at(-1)!;
    expect(systemOf(direct)).toContain("Shared instructions for the Research department:\nCite every source.");
    expect(systemOf(direct)).toContain("Chief of Staff of the Research department");
    await page.screenshot({ path: testInfo.outputPath("departments-sidebar-light.png") });

    // The team map: tiles, cards, a drag that asks before moving a bot.
    await departments.getByRole("button", { name: "Open team map" }).click();
    const map = page.getByRole("dialog", { name: "Team map" });
    await expect(map.getByRole("region", { name: "Research department" })).toBeVisible();
    await expect(map.getByRole("region", { name: "Design department" })).toBeVisible();
    const wren = map.locator('[data-bot-id]').filter({ hasText: "Wren" });
    const target = map.getByRole("region", { name: "Design department" });
    const from = (await wren.boundingBox())!, to = (await target.boundingBox())!;
    await page.mouse.move(from.x + 40, from.y + 20);
    await page.mouse.down();
    await page.mouse.move(from.x + 60, from.y + 40, { steps: 4 });
    await page.mouse.move(to.x + to.width / 2, to.y + to.height / 2, { steps: 12 });
    await page.mouse.up();
    dialog = page.getByRole("dialog", { name: "Move Wren to Design?" });
    await expect(dialog).toBeVisible();
    await dialog.getByRole("button", { name: "Move bot" }).click();
    await expect(target.locator("[data-bot-id]")).toHaveCount(2);
    await page.screenshot({ path: testInfo.outputPath("departments-map-light.png") });

    // The map's composer sends one message to each tagged bot's own chat.
    const before = gateway.completions().length;
    gateway.script([{ text: "Nova here." }, { text: "Orin here." }]);
    const box = map.getByRole("textbox", { name: "Message your bots" });
    await box.fill("@No");
    await expect(map.getByRole("option", { name: /Nova/ })).toBeVisible();
    await box.press("Enter");
    await box.pressSequentially("and @Orin, status?");
    await expect(map.getByRole("status")).toHaveText("Goes to 2 tagged bots, each in its own chat.");
    await box.press("Enter");
    await expect.poll(() => gateway.completions().length, { timeout: 30_000 }).toBe(before + 2);
    const sent = gateway.completions().slice(before);
    expect(sent.map((body) => body.model).sort()).toEqual(["experiential-large", "experiential-small"]);
    expect(sent.some((body) => systemOf(body).includes("You are Nova"))).toBe(true);
    expect(sent.some((body) => systemOf(body).includes("You are Orin"))).toBe(true);
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("departments-map-dark.png") });
    await page.keyboard.press("Escape");
    await map.getByRole("button", { name: "Close team map" }).click();
    await expect(map).toHaveCount(0);
    await page.emulateMedia({ colorScheme: "light" });

    // Delete keeps the bots.
    await departments.getByRole("button", { name: "Actions for Design" }).click();
    await page.getByRole("menuitem", { name: "Delete" }).click();
    await page.getByRole("dialog", { name: "Delete Design?" }).getByRole("button", { name: "Delete department" }).click();
    await expect(departments.getByRole("button", { name: /^Design,/ })).toHaveCount(0);
    await expect(sidebar.getByRole("region", { name: "Bots" }).getByRole("button", { name: /^Nova(,|$)/ })).toBeVisible();
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
