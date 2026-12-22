import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";

/** GP-38: a bot changes an allowed app setting after the person allows it, answers where things are, and saves a scrubbed bug report listed in Diagnostics. */
test.describe.configure({ timeout: 240_000 });

const sidebarOf = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const anyRow = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name: new RegExp(`^${name}(,|$)`) }).first();
const idle = (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 60_000 }).toBe(0);
const toolResults = (gateway: FakeGateway) => gateway.completions().flatMap((request) => (request.messages as { role: string; content: unknown }[]).filter((entry) => entry.role === "tool").map((entry) => JSON.stringify(entry.content)));
const chatWidth = (page: Page) => page.evaluate(() => getComputedStyle(document.documentElement).getPropertyValue("--crew-chat-width").trim());

async function send(page: Page, text: string) {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}
async function findFile(dir: string, pattern: RegExp): Promise<string | null> {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) { const found = await findFile(path, pattern); if (found) return found; }
    else if (pattern.test(entry.name)) return path;
  }
  return null;
}

test("Crew app tools: a setting changes only after Allow once, the guide says where the board is, and a bug report is kept and listed", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-app-tools-"));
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

    // A change waits on its own card, with Allow once only.
    gateway.script([{ calls: [{ name: "app_settings", arguments: { action: "set", id: "chat-width", value: "wide" } }] }, { text: "The chat is wide now." }]);
    await send(page, "Make the chat wider");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review).toContainText("Changes Crew's own settings. Asked every time.");
    await expect(review.getByRole("button", { name: "Allow for this chat" })).toHaveCount(0);
    expect(await chatWidth(page)).not.toBe("1040px");
    await review.getByRole("button", { name: "Allow once" }).click();
    await expect(page.getByRole("main").getByText("The chat is wide now.")).toBeVisible({ timeout: 30_000 });
    await expect.poll(() => chatWidth(page)).toBe("1040px");
    await idle(page);

    // About and doctor read without asking.
    gateway.script([{ calls: [{ name: "app_settings", arguments: { action: "about", query: "board" } }] }, { calls: [{ name: "app_settings", arguments: { action: "doctor" } }] }, { text: "It is in the Workspace." }]);
    await send(page, "Where is the board?");
    await expect(page.getByRole("main").getByText("It is in the Workspace.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const results = toolResults(gateway);
    expect(results.some((entry) => entry.includes("Workspace > Board"))).toBe(true);
    expect(results.some((entry) => entry.includes("Signed in: yes."))).toBe(true);

    // A bug report: kept on this computer, without the message, keys or secret values.
    await page.evaluate(() => window.desktop.crew.invoke("shell", "saveSecret", { name: "DB_PASSWORD", value: "hunter2-secret-value" }));
    gateway.script([{ calls: [{ name: "report_bug", arguments: { summary: "Board did not load. The password hunter2-secret-value and key sk-ant-abcdefghijklmnopqrst were in the log." } }] }, { text: "Saved a report." }]);
    await send(page, "The board is broken and my private note says pineapple-lighthouse");
    await expect(page.getByRole("main").getByText("Saved a report.")).toBeVisible({ timeout: 30_000 });
    const file = await findFile(join(root, "app"), /^bug-.*\.json$/);
    expect(file).not.toBeNull();
    const text = await readFile(file!, "utf8");
    expect(text).toContain("Board did not load.");
    for (const leaked of ["hunter2-secret-value", "sk-ant-abcdefghijklmnopqrst", "pineapple-lighthouse"]) expect(text).not.toContain(leaked);

    // Settings > Diagnostics lists it (search reaches Diagnostics with Advanced mode off).
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const settings = page.getByRole("dialog", { name: "Settings", exact: true });
    await settings.getByRole("searchbox", { name: "Search settings" }).fill("Bug reports");
    await settings.getByRole("list", { name: "Search settings" }).getByRole("button").filter({ hasText: "Bug reports" }).first().click();
    await expect(settings.getByRole("region", { name: "Bug reports" })).toContainText(file!.split("/").at(-1)!);
    expect(errors).toEqual([]);
  } finally {
    await app?.close().catch(() => undefined);
    await gateway.close();
    await rm(root, { recursive: true, force: true });
  }
});
