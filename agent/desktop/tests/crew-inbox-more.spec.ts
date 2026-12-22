import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, openWorkspaceEntry, starterCrew } from "./crew-helpers.js";

/** The Inbox's headline, All and My work, the filter bar, Sign-ins answered in place, and the board's channel Catch up. */
test.describe.configure({ timeout: 240_000 });

const sidebarOf = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const anyRow = (page: Page, name: string) => sidebarOf(page).getByRole("button", { name: new RegExp(`^${name}(,|$)`) }).first();
const idle = (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 60_000 }).toBe(0);
async function sendTo(page: Page, name: string, text: string) {
  await page.evaluate(async ([name, text]) => {
    const bot = (await window.desktop.crew.roster()).bots.find((entry) => entry.name === name)!;
    await window.desktop.crew.send({ kind: "bot", id: bot.id }, text!);
  }, [name, text]);
}
async function choose(scope: ReturnType<Page["getByRole"]>, label: string, option: string | RegExp) {
  await scope.getByRole("button", { name: new RegExp(`^${label}: `) }).click();
  await scope.page().getByRole("menuitemcheckbox", { name: option }).or(scope.page().getByRole("menuitem", { name: option })).first().click();
}

async function withCrew(body: (context: { app: ElectronApplication; page: Page; gateway: FakeGateway; errors: string[] }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-inbox-more-"));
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

test("Crew inbox: the headline counts what needs you, My work lists only that, and the filter bar narrows by bot and status", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    // One finished reply (Wren) and one approval (Nova).
    gateway.script([{ text: "All done here." }]);
    await sendTo(page, "Wren", "finish something");
    await idle(page);
    gateway.script([{ calls: [{ name: "write", arguments: { path: "a.md", content: "a" } }] }, { text: "Wrote it." }]);
    await sendTo(page, "Nova", "write a file");
    await expect(sidebarOf(page).getByRole("button", { name: "Nova, waiting for your approval" })).toBeVisible({ timeout: 30_000 });
    await anyRow(page, "Orin").click();
    await page.keyboard.press("ControlOrMeta+Shift+I");
    const inbox = page.getByRole("complementary", { name: "Inbox" });
    await expect(inbox.getByRole("status").filter({ hasText: /need/ })).toHaveText("1 thing needs you");
    await inbox.getByRole("radio", { name: "My work" }).click();
    const forYou = inbox.getByRole("region", { name: "For you" });
    await expect(forYou.getByRole("listitem")).toHaveCount(1);
    await expect(forYou).toContainText("Nova");
    await expect(inbox.getByRole("button", { name: /^Done/ })).toHaveCount(0);
    await inbox.getByRole("radio", { name: "All" }).click();
    // Settle the approval in Nova's chat, then come back to the Inbox.
    await anyRow(page, "Nova").click();
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Decline" }).click();
    await idle(page);
    await page.keyboard.press("ControlOrMeta+Shift+I");

    // Orin and Wren both at work: Who Orin and Status Working shows Orin only; Clear filters restores both.
    gateway.script([{ text: "Slow one.", delayMs: 8_000 }, { text: "Slow two.", delayMs: 8_000 }]);
    await sendTo(page, "Orin", "work a while");
    await sendTo(page, "Wren", "work a while too");
    const active = inbox.getByRole("region", { name: "Active" });
    await expect(active).toContainText("Orin", { timeout: 15_000 });
    await expect(active).toContainText("Wren");
    const filters = inbox.getByRole("group", { name: "Filters" });
    await choose(filters, "Who", "Orin");
    await choose(filters, "Status", "Working");
    await expect(active).toContainText("Orin");
    await expect(active).not.toContainText("Wren");
    await filters.getByRole("button", { name: "Clear filters" }).click();
    await expect(active).toContainText("Wren");
    expect(errors).toEqual([]);
  });
});

test("Crew inbox: a bot's login request is answered from the Inbox, and the board's Catch up builds an editable request for a channel", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    gateway.script([{ calls: [{ name: "request_login", arguments: { site: "https://app.example.com/login", why: "To read the invoices." } }] }, { text: "Thanks, signing in." }]);
    await sendTo(page, "Nova", "read the invoices");
    await anyRow(page, "Orin").click();
    await page.keyboard.press("ControlOrMeta+Shift+I");
    const inbox = page.getByRole("complementary", { name: "Inbox" });
    const form = inbox.getByRole("region", { name: "Sign-ins" }).getByRole("form", { name: "Login for app.example.com" });
    await expect(form).toBeVisible({ timeout: 30_000 });
    await form.getByLabel("Password", { exact: true }).fill("hunter22");
    await form.getByRole("button", { name: "Save login" }).click();
    await expect(inbox.getByRole("region", { name: "Sign-ins" })).toHaveCount(0, { timeout: 15_000 });
    await idle(page);
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("The user saved a login for app.example.com");
    await page.keyboard.press("ControlOrMeta+Shift+I");

    // A board card, then Board > Catch up > Launch team > Last day: the request names it; Send starts the lead's turn with the edited text.
    await page.evaluate(() => window.desktop.crew.invoke("board", "create", { title: "Pricing page draft" }));
    await openWorkspaceEntry(page, "Board");
    await page.getByRole("button", { name: "Catch up" }).click();
    const dialog = page.getByRole("dialog", { name: "Catch up" });
    await choose(dialog, "Catch up on", "#Launch team");
    await dialog.getByRole("radio", { name: "Last day" }).click();
    const request = dialog.getByRole("textbox", { name: "Request to the channel's lead" });
    await expect(request).toContainText("Pricing page draft");
    await request.fill("Catch me up on the pricing page, please.");
    gateway.script([{ text: "Here is the catch-up." }]);
    await dialog.getByRole("button", { name: "Send" }).click();
    await expect(page.getByRole("main").getByText("Here is the catch-up.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const users = (gateway.completions().at(-1)!.messages as { role: string; content: unknown }[]).filter((entry) => entry.role === "user");
    expect(JSON.stringify(users.at(-1))).toContain("Catch me up on the pricing page, please.");
    expect(errors).toEqual([]);
  });
});

test("Crew inbox: a question shows what the bot wrote before it, board cards waiting on you and in review are under My work, and an app request is answered in place", async () => {
  await withCrew(async ({ page, gateway, errors }) => {
    // A routine-style report, then the question in the same reply.
    gateway.script([{ lead: "Sales rose 12% this week; returns fell.", calls: [{ name: "ask_user", arguments: { question: "Should I send this to the team?", options: ["Yes", "No"] } }] }]);
    await sendTo(page, "Nova", "weekly report");
    // A card in Review, and an app request from Orin.
    await page.evaluate(async () => {
      const card = await window.desktop.crew.invoke("board", "create", { title: "Launch checklist" }) as { id: string };
      await window.desktop.crew.invoke("board", "move", card.id, "review");
    });
    await idle(page);
    gateway.script([{ calls: [{ name: "request_connector", arguments: { app: "GitHub", reason: "To read the open issues." } }] }, { text: "Waiting for GitHub." }]);
    await sendTo(page, "Orin", "look at the issues");
    await idle(page);

    await anyRow(page, "Wren").click();
    await page.keyboard.press("ControlOrMeta+Shift+I");
    const inbox = page.getByRole("complementary", { name: "Inbox" });
    await inbox.getByRole("radio", { name: "My work" }).click();
    await expect(inbox.getByRole("region", { name: "Board cards to review" })).toContainText("Launch checklist");
    const apps = inbox.getByRole("region", { name: "Apps to connect" });
    await expect(apps).toContainText("Orin asks to connect GitHub");
    await expect(apps).toContainText("To read the open issues.");
    await expect(apps.getByRole("button", { name: /GitHub/ }).first()).toBeVisible();
    // Not now puts the request away.
    await apps.getByRole("button", { name: "Not now" }).click();
    await expect(apps).toHaveCount(0);

    // The question's reading pane: the report above the question.
    await inbox.getByRole("radio", { name: "All" }).click();
    await inbox.getByRole("button", { name: /Should I send this to the team\?/ }).first().click();
    const context = inbox.getByLabel("What Nova wrote before asking");
    await expect(context).toHaveText("Sales rose 12% this week; returns fell.");
    expect(await context.evaluate((node) => {
      const question = node.parentElement!.querySelector("h3")!;
      return !!(node.compareDocumentPosition(question) & Node.DOCUMENT_POSITION_FOLLOWING);
    })).toBe(true);

    // The card opens on the board from the Inbox.
    await inbox.locator(".crew-inbox-back").click();
    await inbox.getByRole("radio", { name: "My work" }).click();
    await inbox.getByRole("region", { name: "Board cards to review" }).getByRole("button", { name: /Launch checklist/ }).click();
    await expect(page.getByRole("dialog", { name: /Launch checklist/ }).or(page.getByRole("heading", { name: "Launch checklist" })).first()).toBeVisible();
    expect(errors).toEqual([]);
  });
});
