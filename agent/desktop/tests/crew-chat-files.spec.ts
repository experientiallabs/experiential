import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { readdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { makePdf } from "../src/main/crew-features/files.fixture.js";
import { box, idle, say, withCrew } from "./crew-chat-helpers.js";
import { openWorkspaceEntry } from "./crew-helpers.js";

const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const filesPage = (page: Page) => page.getByRole("region", { name: "Files page" });

async function pick(app: ElectronApplication, page: Page, paths: string[]) {
  await app.evaluate(({ dialog }, filePaths) => { dialog.showOpenDialog = (async () => ({ canceled: false, filePaths })) as typeof dialog.showOpenDialog; }, paths);
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await page.getByRole("menuitem", { name: "Attach files" }).click();
}

async function approveWrite(page: Page) {
  const review = page.getByRole("region", { name: "Tool approval" });
  await expect(review).toBeVisible({ timeout: 30_000 });
  await review.getByRole("button", { name: "Allow for this chat" }).click();
}

async function botFolder(page: Page, name: string): Promise<{ id: string; dir: string }> {
  return page.evaluate(async (botName) => {
    const bot = (await window.desktop.crew.roster()).bots.find((entry) => entry.name === botName)!;
    const info = await window.desktop.crew.invoke("files", "folderInfo", { kind: "bot", id: bot.id }) as { path: string };
    return { id: bot.id, dir: info.path };
  }, name);
}

test("Crew files: Every bot lists each bot's files and narrows to one; an attachment the bot changed compares with what you sent", async ({}, testInfo) => {
  test.setTimeout(180_000);
  await withCrew(async (page, gateway, app) => {
    const other = await page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name !== "Nova")!.name);

    // Nova gets draft.txt as an attachment and rewrites it.
    const draft = testInfo.outputPath("draft.txt");
    await writeFile(draft, "First version line\nShared line\n");
    await pick(app, page, [draft]);
    gateway.script([{ calls: [{ name: "write", arguments: { path: "attachments/draft.txt", content: "Second version line\nShared line\n" } }] }, { text: "I rewrote draft.txt." }]);
    await say(page, "Rewrite the draft");
    await approveWrite(page);
    await expect(page.getByText("I rewrote draft.txt.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    // Attached, then rewritten by the bot: one changed file, not a new one.
    await expect(page.getByRole("region", { name: "Changed this turn" })).toContainText("1 file changed");

    // A second bot writes a file of its own.
    await sidebar(page).getByRole("button", { name: other, exact: true }).click();
    gateway.script([{ calls: [{ name: "write", arguments: { path: "theirs.md", content: "# Theirs\n" } }] }, { text: "Wrote theirs.md." }]);
    await say(page, "Write a file");
    await approveWrite(page);
    await expect(page.getByText("Wrote theirs.md.")).toBeVisible({ timeout: 30_000 });
    await idle(page);

    // Files > Every bot: both bots, each under its name; the select narrows to one.
    await openWorkspaceEntry(page, "Files");
    const files = filesPage(page);
    await files.getByRole("navigation", { name: "Folders" }).getByRole("button", { name: "Every bot", exact: true }).click();
    await expect(files.getByRole("region", { name: "Nova", exact: true }).getByRole("button", { name: /^attachments\/draft\.txt / })).toBeVisible();
    await expect(files.getByRole("region", { name: other, exact: true }).getByRole("button", { name: /^theirs\.md / })).toBeVisible();
    await files.getByRole("button", { name: /^Show the Library of:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: other, exact: true }).click();
    await expect(files.getByRole("region", { name: "Nova", exact: true })).toHaveCount(0);
    await expect(files.getByRole("region", { name: other, exact: true }).getByRole("button", { name: /^theirs\.md / })).toBeVisible();
    await files.getByRole("button", { name: /^Show the Library of:/ }).click();
    await page.getByRole("menuitemcheckbox", { name: "Every bot", exact: true }).click();

    // The changed attachment: what changed in the run, and the comparison with the copy you sent.
    await files.getByRole("region", { name: "Nova", exact: true }).getByRole("button", { name: /^attachments\/draft\.txt / }).click();
    const preview = files.getByRole("region", { name: "Preview of draft.txt" });
    await preview.getByRole("button", { name: "View changes" }).click();
    const changed = preview.getByRole("region", { name: "What changed in draft.txt" });
    await expect(changed.getByRole("row").filter({ hasText: "Removed:" })).toContainText("First version line");
    await expect(changed.getByRole("row").filter({ hasText: "Added:" })).toContainText("Second version line");
    await preview.getByRole("button", { name: "Compare with what you sent" }).click();
    const compared = preview.getByRole("region", { name: "draft.txt compared with what you sent" });
    await expect(compared.getByRole("heading", { name: "Compared with what you sent" })).toBeVisible();
    await expect(compared.getByRole("row").filter({ hasText: "Removed:" })).toContainText("First version line");
    await expect(compared.getByRole("row").filter({ hasText: "Added:" })).toContainText("Second version line");
  });
});

test("Crew files: attach_file shows a finished PDF as a file row that opens its viewer; Team files says how much of its room is used", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway, app) => {
    const nova = await botFolder(page, "Nova");
    await writeFile(join(nova.dir, "report.pdf"), makePdf([["Quarterly report", "Revenue grew"]]));
    gateway.script([{ calls: [{ name: "attach_file", arguments: { path: "report.pdf" } }] }, { text: "Here is the report." }]);
    await say(page, "Show me the report");
    await expect(page.getByText("Here is the report.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await page.locator("button.crew-file-row", { hasText: "report.pdf" }).click();
    const pane = page.getByRole("complementary", { name: "report.pdf" });
    await expect(pane).toContainText("PDF · 1 page");
    await expect(pane).toContainText("Quarterly report");

    // Team files: an upload, then the usage line.
    await writeFile(join(nova.dir, "..", "upload.txt"), "team note");
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [path] })) as typeof dialog.showOpenDialog; }, join(nova.dir, "..", "upload.txt"));
    await openWorkspaceEntry(page, "Files");
    const files = filesPage(page);
    await files.getByRole("button", { name: "Upload" }).click();
    await expect(files.getByRole("button", { name: /^upload\.txt (?!actions)/ })).toBeVisible();
    await expect(files.getByText(/of 5 GB used/)).toHaveText("9 B of 5 GB used");
  });
});

test("Crew files: Settings > Chat > Attachments clears every copy after a confirm, and deleting a conversation removes its attachments", async ({}, testInfo) => {
  test.setTimeout(150_000);
  await withCrew(async (page, gateway, app) => {
    const nova = await botFolder(page, "Nova");
    const note = testInfo.outputPath("note.txt");
    await writeFile(note, "hello");
    await pick(app, page, [note]);
    gateway.script([{ text: "Got it." }]);
    await say(page, "Here is a note");
    await expect(page.getByText("Got it.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(await readdir(join(nova.dir, "attachments"))).toEqual(["note.txt"]);
    // The file you attached is yours: the reply does not list it as a change the bot made.
    await expect(page.getByRole("region", { name: "Changed this turn" })).toHaveCount(0);

    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const settings = page.getByRole("dialog", { name: "Settings", exact: true });
    await settings.getByRole("tab", { name: "Chat", exact: true }).click();
    await expect(settings.getByText("Copies in conversations: 1 files (5 B).")).toBeVisible();
    await settings.getByRole("button", { name: "Clear", exact: true }).click();
    const confirm = page.getByRole("alertdialog", { name: "Clear attachments?" });
    await confirm.getByRole("button", { name: "Clear", exact: true }).click();
    await expect(settings.getByRole("status").filter({ hasText: "Files removed:" })).toHaveText("Files removed: 1 (5 B freed)");
    expect(await readdir(join(nova.dir, "attachments"))).toEqual([]);
    await page.keyboard.press("Escape");

    // A thread with an attachment: deleting the thread removes its folder and the copy in it.
    await page.keyboard.press("ControlOrMeta+Shift+N");
    await expect(page.locator("main > header")).toContainText("New conversation");
    await pick(app, page, [note]);
    gateway.script([{ text: "Thread got it." }]);
    await say(page, "Another note");
    await expect(page.getByText("Thread got it.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const thread = await page.evaluate(async (botId) => {
      const bot = (await window.desktop.crew.roster()).bots.find((entry) => entry.id === botId)!;
      const id = bot.threads.find((entry) => entry !== bot.conversationId)!;
      return (await window.desktop.state()).conversations.find((entry) => entry.id === id)!.workspace;
    }, nova.id);
    expect(await readdir(join(thread, "attachments"))).toEqual(["note.txt"]);
    // The native confirm answers Delete.
    await app.evaluate(({ dialog }) => { dialog.showMessageBox = (async () => ({ response: 1, checkboxChecked: false })) as typeof dialog.showMessageBox; });
    await box(page).fill("/delete");
    await box(page).press("Enter");
    await expect(page.getByText("Conversation deleted")).toBeVisible();
    // A new conversation works in its own private folder, which goes with it.
    await expect.poll(async () => readdir(thread).then(() => "kept", () => "removed")).toBe("removed");
    expect(await readdir(nova.dir)).not.toContain("note.txt");
  });
});
