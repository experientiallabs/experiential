import { _electron as electron, expect, test, type ElectronApplication, type Locator, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openWorkspaceEntry } from "./crew-helpers.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const row = (page: Page, name: string) => sidebar(page).getByRole("button", { name: new RegExp(`^${name}(,|$)`) }).first();
const input = (page: Page) => page.getByRole("textbox", { name: "Message" });
/** Every request's newest user message, as text. */
const userTexts = (gateway: FakeGateway) => gateway.completions().map((body) => JSON.stringify((body.messages as { role: string; content: unknown }[]).filter((message) => message.role === "user").at(-1) ?? ""));
const requestTexts = (gateway: FakeGateway) => gateway.completions().map((body) => JSON.stringify(body));

async function withCrew(run: (page: Page, gateway: FakeGateway, app: ElectronApplication) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-board-deps-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const saved = await holdTestCredentials(root);
    app = await electron.launch({ chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
        ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
        EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
        EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off" },
    });
    await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    const page = await app.firstWindow();
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    await expect(row(page, "Nova")).toBeVisible();
    await run(page, gateway, app);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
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

async function say(page: Page, text: string) {
  await input(page).fill(text);
  await input(page).press("Enter");
}

test("Crew board: a batch of cards is added whole, a card waits for the one it needs, and starts once that is done", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway, app) => {
    await row(page, "Nova").click();
    const sixteen = Array.from({ length: 16 }, (_value, index) => ({ title: `Step ${index + 1}` }));
    gateway.script([
      { calls: [{ name: "board_add_card", arguments: { items: sixteen } }] },
      { calls: [{ name: "board_add_card", arguments: { items: [{ title: "Draft", owner: "Orin" }, { title: "Review", owner: "Orin", needs: ["Draft"], labels: ["launch"] }] } }] },
      { text: "Both cards are on the board." },
      { text: "Drafted." },
      { text: "Reviewed." },
    ]);
    await say(page, "Plan the launch post");
    await expect(page.getByText("Both cards are on the board.")).toBeVisible({ timeout: 30_000 });
    // The 16-item call was refused whole.
    expect(requestTexts(gateway).some((text) => text.includes("items: expected at most 15 items"))).toBe(true);

    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1800, 900));
    await expect.poll(() => page.evaluate(() => window.innerWidth)).toBeGreaterThan(1700);
    await openWorkspaceEntry(page, "Board");
    const board = page.getByRole("region", { name: "Board", exact: true });
    await expect(board.locator(".board-card")).toHaveCount(2);
    // Orin works on Draft alone; Review waits for it.
    const review = board.getByRole("region", { name: "Review" }).getByRole("button", { name: "Draft", exact: true });
    await expect(review).toBeVisible({ timeout: 30_000 });
    const waiting = board.getByRole("region", { name: "To do" }).getByRole("button", { name: "Review", exact: true });
    await expect(waiting).toContainText("Waiting for Draft");
    await expect(waiting).toContainText("launch");
    const prompted = () => userTexts(gateway).filter((text) => text.includes("Please work on this card"));
    expect(prompted()).toHaveLength(1);
    expect(prompted()[0]).toContain("Draft");

    // The card shows what it waits for; a loop is not offered.
    await waiting.click();
    const dialog = page.getByRole("dialog", { name: "Review" });
    await expect(dialog.getByText("Waiting for Draft")).toBeVisible();
    await expect(dialog.getByRole("button", { name: "Stop waiting for Draft" })).toBeVisible();
    await page.keyboard.press("Escape");

    // Approving Draft (to Done) starts Review, with what Draft delivered.
    await drag(page, review, board.getByRole("region", { name: "Done" }).locator(".board-cards"));
    await expect.poll(() => prompted().length, { timeout: 30_000 }).toBe(2);
    expect(prompted()[1]).toContain("Review");
    expect(prompted()[1]).toContain("Done before it:");
  });
});

test("Crew problems: the Chief of Staff gets the report by default and the row opens it; a failed hand-off goes only to the bot that handed it", async () => {
  test.setTimeout(150_000);
  await withCrew(async (page, gateway) => {
    await row(page, "Nova").click({ button: "right" });
    for (const item of ["More", "Make Chief of Staff"]) await page.getByRole("menuitem", { name: item, exact: true }).click();

    await row(page, "Wren").click();
    gateway.script([{ status: 400, error: "The model rejected this request." }, { text: "Wren's model refused it.\nSwitch Wren to another model." }]);
    await say(page, "Draft the plan");
    const workspace = page.getByRole("region", { name: "Workspace" });
    await sidebar(page).getByRole("button", { name: "Workspace", exact: true }).click();
    await expect(workspace.getByRole("button", { name: "Problems to look at" })).toHaveAttribute("aria-description", "1", { timeout: 30_000 });
    await workspace.getByRole("button", { name: "Problems to look at" }).click();
    const problems = page.getByRole("region", { name: "Problems to look at" });
    const problem = problems.getByRole("listitem", { name: /^Wren: The model rejected this request/ });
    await expect(problem).toContainText("Nova: Wren's model refused it.", { timeout: 30_000 });
    // With no choice made, the page says problems go to the Chief of Staff.
    await expect(problems.getByRole("button", { name: "Report problems to" })).toContainText("Chief of Staff (Nova)");
    await problem.getByRole("button", { name: "Open report" }).click();
    await expect(problems).toHaveCount(0);
    await expect(page.getByRole("heading", { name: "Nova", exact: false }).first()).toBeVisible();
    await expect(page.getByText("Switch Wren to another model.")).toBeInViewport();
    // The report is about a problem, not a request from the person.
    expect(userTexts(gateway).at(-1)).toContain("information only");

    // In the channel, Nova hands work to Orin and Orin's run fails: Nova hears why, Problems stays as it was.
    await row(page, "Launch team").click();
    gateway.script([
      { calls: [{ name: "coordinate_bots", arguments: { assignments: [{ bot: "Orin", task: "Research pricing" }] } }] },
      { text: "Handed to Orin." },
      { status: 400, error: "Orin's model refused the task." },
    ]);
    await say(page, "Plan the pricing page");
    // Handing work over asks once in a chat.
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("Orin couldn't finish what Nova handed over: 400", { exact: false })).toBeVisible({ timeout: 30_000 });
    await expect.poll(() => gateway.completions().length).toBeGreaterThan(4);
    await sidebar(page).getByRole("button", { name: "Workspace", exact: true }).click();
    await expect(workspace.getByRole("button", { name: "Problems to look at" })).toHaveAttribute("aria-description", "1");
    await page.keyboard.press("Escape");
    gateway.script([{ text: "I'll take the pricing research myself." }]);
    await row(page, "Launch team").click();
    await say(page, "How is the pricing going?");
    await expect(page.getByText("I'll take the pricing research myself.")).toBeVisible({ timeout: 30_000 });
    expect(requestTexts(gateway).at(-1)).toContain("Orin couldn't finish what Nova handed over");
  });
});

test("Crew board: a channel card runs in its own thread with the card's status on the thread row, takes a team file as its result, and a problem there names the thread", async () => {
  test.setTimeout(150_000);
  await withCrew(async (page, gateway) => {
    await page.evaluate(() => window.desktop.crew.invoke("files", "uploadBytes", "", "brief.md", new TextEncoder().encode("# Pricing brief\n")));
    await openWorkspaceEntry(page, "Board");
    const board = page.getByRole("region", { name: "Board", exact: true });
    await board.getByRole("button", { name: "New card", exact: true }).click();
    const create = page.getByRole("dialog", { name: "New card" });
    await create.getByLabel("Title").fill("Pricing page");
    await create.getByRole("button", { name: /^Owner:/ }).click();
    await page.getByRole("menu", { name: "Owner" }).getByRole("menuitemcheckbox", { name: "Orin" }).click();
    await create.getByRole("button", { name: /^Channel:/ }).click();
    await page.getByRole("menu", { name: "Channel" }).getByRole("menuitemcheckbox", { name: "#Launch team" }).click();
    gateway.script([{ text: "Pricing drafted." }]);
    await create.getByRole("button", { name: "Add card" }).click();
    await expect(board.getByRole("region", { name: "Review" }).getByRole("button", { name: "Pricing page", exact: true })).toBeVisible({ timeout: 30_000 });
    // The work went to Orin in a thread of its own, not in the channel's main thread or Orin's chat.
    expect(userTexts(gateway).at(-1)).toContain("@Orin Please work on this card");
    const thread = await page.evaluate(async () => {
      const roster = await window.desktop.crew.roster();
      const cards = await window.desktop.crew.invoke("board", "list") as { title: string; threadId: string | null }[];
      return { id: cards.find((card) => card.title === "Pricing page")!.threadId, main: roster.channels[0]!.conversationId };
    });
    expect(thread.id).toBeTruthy();
    expect(thread.id).not.toBe(thread.main);

    // A team file as the card's result opens on the Files page.
    await board.getByRole("button", { name: "Pricing page", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "Pricing page" });
    await dialog.getByRole("button", { name: /^Result file:/ }).click();
    await page.getByRole("menu", { name: "Result file" }).getByRole("menuitemcheckbox", { name: "brief.md" }).click();
    await dialog.getByRole("button", { name: "Open brief.md" }).click();
    await expect(page.getByRole("region", { name: "Preview of brief.md" })).toBeVisible();
    await page.keyboard.press("Escape");

    // The channel's thread list shows the card's column on its thread.
    await row(page, "Launch team").click();
    const threadRow = page.locator(".crew-bp-row", { hasText: "Pricing page" }).first();
    await expect(threadRow.locator(".crew-thread-chip")).toHaveText("Review");
    await expect(threadRow.locator(".crew-thread-chip")).toHaveAttribute("title", "Board card \"Pricing page\": Review");

    // A run that fails in that thread is a problem located in it.
    await threadRow.click();
    gateway.script([{ status: 400, error: "The model rejected this request." }]);
    await say(page, "@Orin add a FAQ");
    await sidebar(page).getByRole("button", { name: "Workspace", exact: true }).click();
    const workspace = page.getByRole("region", { name: "Workspace" });
    await expect(workspace.getByRole("button", { name: "Problems to look at" })).toHaveAttribute("aria-description", "1", { timeout: 30_000 });
    await workspace.getByRole("button", { name: "Problems to look at" }).click();
    await expect(page.getByRole("region", { name: "Problems to look at" }).getByRole("listitem").first()).toContainText("Failed in its thread #Pricing page");
  });
});
