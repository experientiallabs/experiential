import { _electron as electron, expect, test, type ElectronApplication, type Locator, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import {  } from "./crew-helpers.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));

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
/** A real HTML5 drag: Chromium starts one only after the pointer moves a few pixels. */
async function drag(page: Page, source: Locator, target: Locator) {
  const from = (await source.boundingBox())!, to = (await target.boundingBox())!;
  await page.mouse.move(from.x + 20, from.y + 10);
  await page.mouse.down();
  await page.mouse.move(from.x + 40, from.y + 20, { steps: 4 });
  await page.mouse.move(to.x + to.width / 2, to.y + 24, { steps: 10 });
  await page.mouse.up();
}
const lastUserText = (body: Record<string, unknown>) => JSON.stringify((body.messages as { role: string; content: unknown }[]).filter((message) => message.role === "user").at(-1));

test("Crew board: a bot adds a card, a drag to Done survives a restart, work and problems move cards", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-board-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();

    // A bot's board_add_card needs no approval and shows the card in the transcript.
    gateway.script([
      { calls: [{ name: "board_add_card", arguments: { title: "Write the launch post", detail: "Two paragraphs." } }] },
      { text: "I put it on the board." },
    ]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Track the launch post on the board");
    await input.press("Enter");
    const toolCard = page.getByRole("region", { name: "Board card Write the launch post" });
    await expect(toolCard).toContainText("Nova", { timeout: 30_000 });
    await expect(toolCard).toContainText("To do");
    await expect(page.getByText("I put it on the board.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions()[0]!.tools)).toContain("board_add_card");

    // The card sits in To do under Nova; dragging it to Done saves the move.
    await toolCard.getByRole("button", { name: "Open board" }).click();
    const board = page.getByRole("region", { name: "Board", exact: true });
    await expect(page.getByRole("dialog", { name: "Write the launch post" })).toBeVisible();
    await page.keyboard.press("Escape");
    const todo = board.getByRole("region", { name: "To do" }), done = board.getByRole("region", { name: "Done" });
    const card = board.getByRole("button", { name: "Write the launch post", exact: true });
    await expect(todo.getByRole("button", { name: "Write the launch post", exact: true })).toContainText("Nova");
    // Wide enough to see To do and Done together (narrower windows scroll the columns).
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1800, 900));
    await expect.poll(() => page.evaluate(() => window.innerWidth)).toBeGreaterThan(1700);
    await drag(page, card, done.locator(".board-cards"));
    await expect(done.getByRole("button", { name: "Write the launch post", exact: true })).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(board).toHaveCount(0);

    // A card the user adds and hands to Orin: its run's prompt carries the card, and its end moves it to Review.
    // A card the person assigns to Orin starts Orin's work without a click; the run's end moves it to Review.
    await sidebar.getByRole("button", { name: /^Board/ }).click();
    await board.getByRole("button", { name: "New card", exact: true }).click();
    const create = page.getByRole("dialog", { name: "New card" });
    await create.getByLabel("Title").fill("Summarize the market notes");
    await create.getByRole("button", { name: /^Owner:/ }).click();
    await page.getByRole("menu", { name: "Owner" }).getByRole("menuitemcheckbox", { name: "Orin" }).click();
    gateway.script([{ text: "Summary written." }]);
    await create.getByRole("button", { name: "Add card" }).click();
    await expect(board.getByRole("region", { name: "Review" }).getByRole("button", { name: "Summarize the market notes", exact: true })).toBeVisible({ timeout: 30_000 });
    expect(lastUserText(gateway.completions().at(-1)!)).toContain("Summarize the market notes");

    // At 1220 pixels the board fits: no sideways scrolling.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1220, 840));
    await expect.poll(() => page.evaluate(() => window.innerWidth)).toBeLessThan(1300);
    await expect(board.getByRole("button", { name: /^Show Done/ })).toBeVisible();
    expect(await page.evaluate(() => { const columns = document.querySelector(".board-columns")!; return columns.scrollWidth <= columns.clientWidth && document.documentElement.scrollWidth <= window.innerWidth; })).toBe(true);

    // A failed run appears in Problems to look at; Try again resends to the same chat and closes it.
    await page.keyboard.press("Escape");
    await sidebar.getByRole("button", { name: "Wren", exact: true }).click();
    gateway.script([{ status: 400, error: "The model rejected this request." }]);
    await input.fill("Draft the plan");
    await input.press("Enter");
    await sidebar.getByRole("button", { name: "Workspace", exact: true }).click();
    await expect(page.getByRole("region", { name: "Workspace" }).getByRole("button", { name: "Problems to look at" })).toHaveAttribute("aria-description", "1", { timeout: 30_000 });
    await page.getByRole("region", { name: "Workspace" }).getByRole("button", { name: "Problems to look at" }).click();
    const problems = page.getByRole("region", { name: "Problems to look at" });
    const row = problems.getByRole("listitem", { name: /^Wren: The model rejected this request/ });
    await expect(row).toContainText("in its own chat");
    gateway.script([{ text: "Done this time." }]);
    await row.getByRole("button", { name: "Try again" }).click();
    await expect(problems.getByRole("region", { name: "Closed problems" })).toContainText("Fixed", { timeout: 30_000 });
    expect(lastUserText(gateway.completions().at(-1)!)).toContain("Try again");
    expect(errors).toEqual([]);

    // The board survives a restart: the dragged card is still in Done.
    await app.close(); app = undefined;
    const reopened = await launchCrew(root, gateway, (next) => expect(next.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: /^Board/ })).toBeVisible());
    app = reopened.app;
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1800, 900));
    await expect.poll(() => reopened.page.evaluate(() => window.innerWidth)).toBeGreaterThan(1700);
    await reopened.page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: /^Board/ }).click();
    await expect(reopened.page.getByRole("region", { name: "Board", exact: true }).getByRole("region", { name: "Done" })
      .getByRole("button", { name: "Write the launch post", exact: true })).toBeVisible();
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
