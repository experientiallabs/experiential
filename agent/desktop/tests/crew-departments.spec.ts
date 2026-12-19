import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { newFromMenu, runPaletteCommand } from "./crew-helpers.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const systemOf = (body: Record<string, unknown>) => {
  const content = (body.messages as { content: unknown }[])[0]?.content;
  return typeof content === "string" ? content : JSON.stringify(content);
};

async function launchCrew(root: string, gateway: FakeGateway, ready: (page: Page) => Promise<void>): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" },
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
    const departments = sidebar.getByRole("group", { name: "Departments" });
    await newFromMenu(page, "New department");
    let dialog = page.getByRole("dialog", { name: "Create department" });
    await dialog.getByRole("textbox", { name: "Department name" }).fill("Research");
    await dialog.getByRole("checkbox", { name: "Orin" }).check();
    await dialog.getByRole("checkbox", { name: "Wren" }).check();
    await page.screenshot({ path: testInfo.outputPath("departments-create-light.png") });
    await dialog.getByRole("button", { name: "Create department" }).click();
    await expect(departments.getByRole("button", { name: /^Research, 2 bots/ })).toBeVisible();
    await newFromMenu(page, "New department");
    dialog = page.getByRole("dialog", { name: "Create department" });
    await dialog.getByRole("textbox", { name: "Department name" }).fill("research");
    await dialog.getByRole("button", { name: "Create department" }).click();
    await expect(dialog.getByRole("alert")).toContainText("already exists");
    await dialog.getByRole("textbox", { name: "Department name" }).fill("Design");
    await dialog.getByRole("button", { name: "Create department" }).click();
    await expect(departments.getByRole("button", { name: /^Design, 0 bots/ })).toBeVisible();

    // The bot menu moves Nova into Design.
    await sidebar.getByRole("button", { name: "Nova actions" }).click();
    await page.getByRole("menuitem", { name: "More", exact: true }).click();
    await page.getByRole("menuitem", { name: "Move to department…" }).click();
    dialog = page.getByRole("dialog", { name: "Move Nova to a department" });
    await dialog.getByRole("radio", { name: /Design/ }).check();
    await dialog.getByRole("button", { name: "Move bot" }).click();
    await expect(departments.getByRole("button", { name: /^Design, 1 bot/ })).toBeVisible();

    // Shared instructions reach the next turn of a member, with the department chief's role.
    await departments.getByRole("button", { name: "Actions for Research" }).click();
    await page.getByRole("menuitem", { name: "Shared instructions" }).click();
    dialog = page.getByRole("dialog", { name: "Research shared instructions" });
    await dialog.getByRole("textbox", { name: "Instructions" }).fill("Cite every source.");
    // The size limit shows only near it.
    await expect(dialog).not.toContainText("bytes");
    await dialog.getByRole("button", { name: "Save shared instructions" }).click();
    await expect(dialog).toHaveCount(0);
    await sidebar.getByRole("button", { name: "Orin actions" }).click();
    await page.getByRole("menuitem", { name: "More", exact: true }).click();
    await page.getByRole("menuitem", { name: "Make department chief" }).click();
    await expect(departments.getByText("Chief")).toBeVisible();
    await sidebar.getByRole("button", { name: "Orin", exact: true }).first().click();
    gateway.script([{ text: "On it." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("What do you do?");
    await input.press("Enter");
    await expect(page.getByText("On it.")).toBeVisible({ timeout: 30_000 });
    const direct = gateway.completions().at(-1)!;
    expect(systemOf(direct)).toContain("Shared instructions for the Research department:\nCite every source.");
    expect(systemOf(direct)).toContain("chief of the Research department");
    await page.screenshot({ path: testInfo.outputPath("departments-sidebar-light.png") });

    // The crew's Chief of Staff (a separate item) coordinates across departments through their chiefs.
    await sidebar.getByRole("button", { name: "Nova actions" }).click();
    await page.getByRole("menuitem", { name: "More", exact: true }).click();
    await expect(page.getByRole("menuitem", { name: "Make department chief" })).toHaveCount(1);
    await page.getByRole("menuitem", { name: "Make Chief of Staff", exact: true }).click();
    await sidebar.getByRole("button", { name: "Nova", exact: true }).first().click();
    gateway.script([{ text: "Coordinating." }]);
    await input.fill("Plan the launch");
    await input.press("Enter");
    await expect(page.getByText("Coordinating.")).toBeVisible({ timeout: 30_000 });
    const chief = systemOf(gateway.completions().at(-1)!);
    expect(chief).toContain("coordinate their bots across departments through each department's chief");
    expect(chief).toMatch(/- orin: Orin[^\n]*chief of the Research department/);
    expect(chief).not.toContain("- wren:");
    await sidebar.getByRole("button", { name: "Nova actions" }).click();
    await page.getByRole("menuitem", { name: "More", exact: true }).click();
    await page.getByRole("menuitem", { name: "Remove Chief of Staff", exact: true }).click();

    // The team map: tiles, cards, a drag that asks before moving a bot.
    await runPaletteCommand(page, "Team map");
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
    dialog = page.getByRole("alertdialog", { name: "Move Wren to Design?" });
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
    await page.getByRole("alertdialog", { name: "Delete Design?" }).getByRole("button", { name: "Delete department" }).click();
    await expect(departments.getByRole("button", { name: /^Design,/ })).toHaveCount(0);
    await expect(sidebar.getByRole("region", { name: "Bots" }).getByRole("button", { name: /^Nova(,|$)/ })).toBeVisible();
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew departments: pause, coordination and hand-offs, group chats, settings for all bots, memory and templates", async ({}, testInfo) => {
  test.setTimeout(180_000);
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
      const bots = (await window.desktop.crew.roster()).bots;
      await window.desktop.crew.invoke("departments", "create", "Research", bots.filter((bot) => bot.name !== "Nova").map((bot) => bot.id));
    });
    const departments = sidebar.getByRole("group", { name: "Departments" });
    const menu = async (name: string) => {
      await departments.getByRole("button", { name: "Actions for Research" }).click();
      await page.getByRole("menuitem", { name }).click();
    };
    const input = page.getByRole("textbox", { name: "Message" });
    const review = page.getByRole("region", { name: "Tool approval" });

    // Pausing the department stops its bots' own runs until it is resumed.
    await menu("Pause department");
    await expect(departments.getByRole("button", { name: /^Research, paused/ })).toBeVisible();
    await sidebar.getByRole("button", { name: "Orin", exact: true }).first().click();
    gateway.script([{ text: "Should not finish.", delayMs: 3000 }]);
    await input.fill("Start the research");
    await input.press("Enter");
    await expect(page.getByRole("alert").filter({ hasText: "Orin is paused with its department. Resume the department to send it work." })).toBeVisible({ timeout: 30_000 });
    await expect(page.getByLabel("Stop", { exact: true })).toHaveCount(0, { timeout: 30_000 });
    await menu("Resume department");
    await expect(departments.getByRole("button", { name: /^Research, 2 bots/ })).toBeVisible();

    // Each department works on its own by default: Orin cannot hand work to Nova, outside it.
    gateway.script([{ calls: [{ name: "hand_off", arguments: { bot: "Nova", task: "Check the build." } }] }, { text: "Done." }]);
    await page.getByRole("button", { name: "Dismiss error" }).click();
    await input.fill("Ask Nova to check the build");
    await input.press("Enter");
    await review.getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Done.", { exact: true }).last()).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("Couldn't reach Nova: each department works on its own.");

    // With every bot allowed to coordinate, the hand-off reaches Nova's own chat and the map draws it.
    await runPaletteCommand(page, "Team map");
    const map = page.getByRole("dialog", { name: "Team map" });
    await map.getByRole("button", { name: "Coordination" }).click();
    let dialog = page.getByRole("dialog", { name: "Coordination between departments" });
    await dialog.getByRole("radio", { name: /All bots/ }).check();
    await page.screenshot({ path: testInfo.outputPath("departments-coordination-light.png") });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("departments-coordination-dark.png") });
    await page.emulateMedia({ colorScheme: "light" });
    await dialog.getByRole("button", { name: "Save" }).click();
    await expect(dialog).toHaveCount(0);
    await map.getByRole("button", { name: "Close team map" }).click();
    gateway.script([{ calls: [{ name: "hand_off", arguments: { bot: "Nova", task: "Check the build." } }] }, { text: "Done.", delayMs: 400 }, { text: "Done.", delayMs: 4000 }]);
    const before = gateway.completions().length;
    await input.fill("Ask Nova again");
    await input.press("Enter");
    await expect.poll(() => gateway.completions().length, { timeout: 30_000 }).toBe(before + 3);
    expect(gateway.completions().slice(before).some((body) => JSON.stringify(body.messages).includes("Orin handed you this task:"))).toBe(true);
    await runPaletteCommand(page, "Team map");
    await expect(map.locator(".crew-map-line")).not.toHaveCount(0);
    await map.getByRole("button", { name: /Who hands work to whom · 1/ }).click();
    await expect(map.getByRole("region", { name: "Who hands work to whom" })).toContainText("Orin → Nova");
    await page.screenshot({ path: testInfo.outputPath("departments-map-lines-light.png") });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("departments-map-lines-dark.png") });
    await page.emulateMedia({ colorScheme: "light" });

    // A map card opens the bot's settings; Open Everyone makes the group chat of every department.
    await map.locator("[data-bot-id]").filter({ hasText: "Wren" }).getByText("Writer").click();
    await expect(page.getByRole("dialog", { name: "Edit Wren" })).toBeVisible();
    await page.keyboard.press("Escape");
    await map.getByRole("button", { name: "Open Everyone" }).click();
    await expect(map).toHaveCount(0);
    await expect(sidebar.getByRole("button", { name: "Everyone", exact: true })).toBeVisible();

    // Settings for all bots: one model, with a preview of what changes.
    await menu("Settings for all bots…");
    dialog = page.getByRole("dialog", { name: "Settings for all bots in Research" });
    await dialog.getByRole("button", { name: /^Model for every bot/ }).click();
    await page.getByRole("menu", { name: "Model for every bot" }).getByRole("menuitemcheckbox", { name: /experiential-small/i }).click();
    await expect(dialog.getByRole("list", { name: "What each bot gets" })).toContainText("Will change");
    await page.screenshot({ path: testInfo.outputPath("departments-bulk-light.png") });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("departments-bulk-dark.png") });
    await page.emulateMedia({ colorScheme: "light" });
    await dialog.getByRole("button", { name: /Apply to 2 bots/ }).click();
    await expect(dialog.getByRole("status")).toHaveText("2 applied · 0 already set · 0 skipped");
    await dialog.getByRole("button", { name: "Done" }).click();
    expect(await page.evaluate(async () => (await window.desktop.crew.roster()).bots.filter((bot) => bot.name !== "Nova").map((bot) => bot.model))).toEqual(["experiential-small", "experiential-small"]);

    // Department memory: a bot's proposal waits for review; remembered facts reach the next turn.
    await sidebar.getByRole("button", { name: "Wren", exact: true }).first().click();
    gateway.script([{ calls: [{ name: "propose_department_memory", arguments: { kind: "terms", name: "GA", detail: "General availability.", quote: "we ship GA Friday" } }] }, { text: "Proposed." }]);
    await input.fill("Remember GA");
    await input.press("Enter");
    await expect(page.getByText("Proposed.", { exact: true })).toBeVisible({ timeout: 30_000 });
    await menu("Department memory");
    dialog = page.getByRole("dialog", { name: "Research department memory" });
    await dialog.getByRole("region", { name: "Waiting for you" }).getByRole("button", { name: "Remember" }).click();
    const add = dialog.getByRole("form", { name: "Add an entry" });
    await add.getByRole("textbox", { name: "Name" }).fill("Dana");
    await add.getByRole("textbox", { name: "Detail" }).fill("Owns pricing.");
    await add.getByRole("button", { name: "Add" }).click();
    await expect(dialog.getByRole("region", { name: "People" })).toContainText("Owns pricing.");
    await page.screenshot({ path: testInfo.outputPath("departments-memory-light.png") });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("departments-memory-dark.png") });
    await page.emulateMedia({ colorScheme: "light" });
    await page.keyboard.press("Escape");
    gateway.script([{ text: "Noted." }]);
    await input.fill("What do you know?");
    await input.press("Enter");
    await expect(page.getByText("Noted.", { exact: true })).toBeVisible({ timeout: 30_000 });
    expect(systemOf(gateway.completions().at(-1)!)).toContain("- [terms] GA: General availability.");

    // Save as template: the default exporter writes a Crew file of the department's bots and its
    // group chat, which the import review reads back; the JSON template file is still offered.
    const crewFile = join(root, "research.crew.md");
    await app.evaluate(({ dialog }, path) => { dialog.showSaveDialog = (async () => ({ canceled: false, filePath: path })) as unknown as typeof dialog.showSaveDialog; }, crewFile);
    await menu("Save as template…");
    const save = page.getByRole("dialog", { name: "Save Research as a template" });
    const exporters = save.getByRole("radiogroup", { name: "Save as" });
    await expect(exporters.getByRole("radio", { name: "Save a Crew file" })).toBeChecked();
    await expect(exporters.getByRole("radio")).toHaveCount(3);
    await page.screenshot({ path: testInfo.outputPath("departments-template-light.png") });
    await save.getByRole("button", { name: "Save template" }).click();
    await expect(save).toHaveCount(0);
    const markdown = await readFile(crewFile, "utf8");
    expect(markdown).toMatch(/^---\nformat: exp-crew\n/);
    expect(markdown).toContain("kind: team");
    const plan = await page.evaluate(async (text) => {
      const [found] = await window.desktop.crew.invoke("share", "open", { type: "text", text, label: "research.crew.md" }) as { token: string; kind: string; name: string; bots: number; channels: number }[];
      const review = await window.desktop.crew.invoke("share", "review", found!.token) as { bots: { source: string }[]; channels: { source: string }[] };
      return { found, bots: review.bots.map((entry) => entry.source), channels: review.channels.map((entry) => entry.source) };
    }, markdown);
    expect(plan.found).toMatchObject({ kind: "team", name: "Research", bots: 2 });
    expect(plan.bots.sort()).toEqual(["Orin", "Wren"]);
    expect(plan.channels.length).toBe(plan.found!.channels);

    await page.evaluate(() => {
      const saved: { name: string; url: string }[] = (window as unknown as { saved: typeof saved }).saved = [];
      const blobs = (window as unknown as { blobs: Map<string, Blob> }).blobs = new Map();
      const make = URL.createObjectURL.bind(URL);
      URL.createObjectURL = (blob: Blob) => { const url = make(blob); blobs.set(url, blob); return url; };
      HTMLAnchorElement.prototype.click = function () { saved.push({ name: this.download, url: this.href }); };
    });
    await menu("Save as template…");
    await save.getByRole("radiogroup", { name: "Save as" }).getByRole("radio", { name: "Save a template file" }).check();
    await save.getByRole("button", { name: "Save template" }).click();
    const file = await page.evaluate(async () => {
      const { saved, blobs } = window as unknown as { saved: { name: string; url: string }[]; blobs: Map<string, Blob> };
      const entry = saved[0]!;
      return { name: entry.name, body: JSON.parse(await blobs.get(entry.url)!.text()) as { kind: string; bots: { name: string }[] } };
    });
    expect(file.name).toBe("research.crew-department.json");
    expect(file.body.kind).toBe("crew-department-template");
    expect(file.body.bots.map((entry) => entry.name)).toEqual(["Orin", "Wren"]);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
