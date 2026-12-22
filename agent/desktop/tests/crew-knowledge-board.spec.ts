import { expect, test, type Page } from "@playwright/test";
import { writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { appSettings, botNamed, idle, row, send, toolMessages, withCrew } from "./crew-knowledge-helpers.js";

const CALENDAR = resolve("tests/fixtures/calendar-mcp-server.mjs");

async function openProblems(page: Page) {
  await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Workspace", exact: true }).click();
  await page.getByRole("region", { name: "Workspace" }).getByRole("button", { name: "Problems to look at" }).click();
  return page.getByRole("region", { name: "Problems to look at" });
}

test("a watched calendar's meeting that is starting offers Start notes, from a connector answer fenced as untrusted data", async () => {
  await withCrew(async ({ app, page }) => {
    await page.evaluate((command) => window.desktop.addCustomServer({ name: "Cal", transport: "stdio", command: "node", args: [command] }, { enabled: true }), CALENDAR);
    const cal = () => page.evaluate(async () => (await window.desktop.connectors()).find((entry) => entry.name === "Cal" && entry.connectionId));
    await expect.poll(cal, { timeout: 60_000 }).toBeTruthy();
    const nova = await botNamed(page, "Nova");
    await page.evaluate(([bot, id]) => window.desktop.crew.setConnectors(bot!, [id!]), [nova.id, (await cal())!.id]);

    const settings = await appSettings(app, page, "Connectors");
    await settings.getByRole("button", { name: /^Calendar of:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: "Nova" }).click();
    await settings.getByRole("button", { name: /^Calendar:/ }).click({ timeout: 60_000 });
    await page.getByRole("menuitemcheckbox", { name: /list_events/ }).click();
    const offer = settings.getByRole("switch", { name: "Offer notes when a meeting starts" });
    await expect(offer).toBeEnabled();
    await offer.click();
    await expect(page.getByText("Start notes for Weekly standup?")).toBeVisible({ timeout: 30_000 });
    await page.keyboard.press("Escape");
    await page.getByRole("button", { name: "Open meeting notes", exact: true }).first().click();
    await expect(page.getByRole("heading", { name: "Meeting notes", level: 1 })).toBeVisible();
  });
});

test("a team file attaches to a board card from its preview's More menu", async () => {
  await withCrew(async ({ app, page, gateway, root }) => {
    await row(page, "Nova").click();
    gateway.script([{ calls: [{ name: "board_add_card", arguments: { title: "Write the launch post" } }] }, { text: "I put it on the board." }]);
    await send(page, "Track the launch post");
    await expect(page.getByText("I put it on the board.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await writeFile(join(root, "hello.md"), "# Hello\n\nFirst draft.\n");
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [path] }); }, join(root, "hello.md"));
    await openWorkspaceEntry(page, "Files");
    const files = page.getByRole("region", { name: "Files page" });
    await files.getByRole("button", { name: "Upload", exact: true }).click();
    await files.getByRole("button", { name: /^hello\.md (?!actions)/ }).click();
    const pane = files.getByRole("region", { name: "Preview of hello.md" });
    await pane.getByRole("button", { name: "More file actions" }).click();
    await page.getByRole("menuitem", { name: "Attach to a board card..." }).click();
    await page.getByRole("menu", { name: "Board cards" }).getByRole("menuitem", { name: "Write the launch post" }).click();
    await expect(pane).toContainText("Attached to Write the launch post");
    const cards = await page.evaluate(() => window.desktop.crew.invoke("board", "list")) as { title: string; comments: { text: string }[] }[];
    expect(cards.find((card) => card.title === "Write the launch post")!.comments.map((comment) => comment.text).join("\n")).toContain("Team file: hello.md");
  });
});

test("retry_thread reruns a failed thread once; after its retry succeeded it answers that the last turn did not fail", async () => {
  await withCrew(async ({ page, gateway }) => {
    await row(page, "Launch team").click();
    gateway.script([{ text: "Main answer." }]);
    await send(page, "Kick off");
    await expect(page.getByText("Main answer.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await page.getByRole("button", { name: "Threads", exact: true }).click();
    gateway.script([{ status: 400, error: "The model rejected this request." }]);
    const start = page.getByRole("textbox", { name: "Start a thread" });
    await start.fill("Draft the launch copy");
    await start.press("Enter");
    const threads = () => page.evaluate(async () => {
      const channel = (await window.desktop.crew.roster()).channels[0]!;
      return await window.desktop.crew.invoke("rooms", "threads", channel.id) as { conversationId: string; main: boolean }[];
    });
    await expect.poll(async () => (await threads()).length, { timeout: 30_000 }).toBe(2);
    // The thread's turn reaches the gateway (and fails) before anything else is scripted.
    await expect.poll(() => gateway.completions().some((body) => JSON.stringify(body.messages).includes("Draft the launch copy")), { timeout: 30_000 }).toBe(true);
    await idle(page);
    const thread = (await threads()).find((entry) => !entry.main)!;

    await page.getByRole("button", { name: "Conversation", exact: true }).click();
    gateway.script([{ calls: [{ name: "retry_thread", arguments: { thread_id: thread.conversationId } }] }, { text: "Retrying." }, { text: "Copy drafted." }]);
    await send(page, "Retry the copy thread");
    await expect.poll(() => toolMessages(gateway).some((text) => text.includes("Retrying it.")), { timeout: 45_000 }).toBe(true);
    await expect.poll(() => gateway.completions().some((body) => JSON.stringify(body.messages).includes("Try your last turn again")), { timeout: 45_000 }).toBe(true);
    await idle(page);
    const wakes = () => gateway.completions().filter((body) => JSON.stringify((body.messages as { role: string }[]).filter((message) => message.role === "user").at(-1)).includes("Try your last turn again")).length;
    const before = wakes();

    gateway.script([{ calls: [{ name: "retry_thread", arguments: { thread_id: thread.conversationId } }] }, { text: "Nothing to retry." }]);
    await send(page, "Retry it again");
    await expect(page.getByText("Nothing to retry.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(toolMessages(gateway).some((text) => text.includes("That thread's last turn did not fail."))).toBe(true);
    expect(wakes()).toBe(before);
  }, { routingOff: true });
});

test("a board card whose start is refused raises a Could not start problem and tells the person", async () => {
  await withCrew(async ({ page }) => {
    const orin = await botNamed(page, "Orin");
    // Setup: an archived owner refuses every start; the card is handed to it.
    await page.evaluate((id) => window.desktop.crew.archiveBot(id, true), orin.id);
    await page.evaluate((id) => window.desktop.crew.invoke("board", "create", { title: "Summarize the notes", ownerId: id }), orin.id);
    const problems = await openProblems(page);
    const problem = problems.getByRole("listitem", { name: /^Orin: Orin is archived/ });
    await expect(problem).toBeVisible({ timeout: 45_000 });
    await expect(problem).toContainText("Could not start in its own chat");
    await expect.poll(async () => JSON.stringify(await page.evaluate(() => window.desktop.crew.invoke("shell", "feed"))), { timeout: 30_000 }).toContain("Orin hit a problem");
  });
});
