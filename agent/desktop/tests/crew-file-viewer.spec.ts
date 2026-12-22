import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, writeFile } from "node:fs/promises";
import { basename, join } from "node:path";
import { makePdf } from "../src/main/crew-features/files.fixture.js";
import { idle, say, withCrew } from "./crew-chat-helpers.js";

/** Nova's working folder and the home folder of this run. */
async function places(page: Page, app: ElectronApplication): Promise<{ folder: string; home: string }> {
  const folder = await page.evaluate(async () => {
    const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
    return ((await window.desktop.crew.invoke("files", "folderInfo", { kind: "bot", id: nova.id })) as { path: string }).path;
  });
  return { folder, home: await app.evaluate(() => process.env.HOME ?? "") };
}

const pane = (page: Page) => page.locator('aside[data-pane="chat-file"]');
/** Opens a file a reply named, from its link. */
async function openLink(page: Page, name: string) {
  await page.getByRole("button", { name, exact: true }).last().click();
  await expect(pane(page)).toBeVisible();
}

test("Crew files beside a chat: one viewer for reply links, richer viewers, selection comments and outside links", async () => {
  test.setTimeout(180_000);
  await withCrew(async (page, gateway, app) => {
    const { folder, home } = await places(page, app);
    await writeFile(join(folder, "notes.md"), "# Notes\n\nThe plan.\n");
    await writeFile(join(folder, "big.log"), Buffer.alloc(3 * 1024 * 1024, 97));
    await writeFile(join(folder, "run.sh"), "echo hi\n");
    await writeFile(join(folder, "page.html"), "<!doctype html><h1>Hi</h1>");
    await writeFile(join(folder, "a.ts"), "const answer: number = 42;\n");
    await writeFile(join(folder, "two.pdf"), makePdf([["First page"], ["Second page"]]));
    await writeFile(join(folder, "hello.md"), "# Hello\n\nFirst draft of the plan.\n");
    await mkdir(join(home, ".ssh"), { recursive: true });
    await writeFile(join(home, ".ssh", "id_rsa"), "not a real key");
    gateway.script([{ text: "Here: `notes.md`, `big.log`, `run.sh`, `page.html`, `a.ts`, `two.pdf`, `hello.md` and `~/.ssh/id_rsa`." }]);
    await say(page, "Show me the files");
    await expect(page.getByText("Here:", { exact: false }).last()).toBeVisible({ timeout: 30_000 });
    await idle(page);

    // A bare file name in inline code is a link; it opens the Files viewer beside the chat.
    await openLink(page, "notes.md");
    await expect(pane(page).getByRole("heading", { name: "Notes" })).toBeVisible();
    await pane(page).getByRole("button", { name: "View source" }).click();
    await expect(pane(page).locator("tr[data-line='1']")).toContainText("# Notes");

    // A 3 MB log says what the Files page says.
    await openLink(page, "big.log");
    await expect(pane(page).getByText("Too large to preview here. Use Open or Show in folder.")).toBeVisible();

    // A script saves as text by default; Copy path fills the clipboard.
    await openLink(page, "run.sh");
    const asked: string[] = [];
    await app.evaluate(({ dialog }) => {
      (globalThis as { savedAs?: string[] }).savedAs = [];
      dialog.showSaveDialog = (async (_window: unknown, options: { defaultPath?: string }) => {
        (globalThis as { savedAs?: string[] }).savedAs!.push(options.defaultPath ?? "");
        return { canceled: true, filePath: undefined };
      }) as unknown as typeof dialog.showSaveDialog;
    });
    await pane(page).getByRole("button", { name: "More file actions" }).click();
    await page.getByRole("menuitem", { name: "Save a copy" }).click();
    await expect.poll(async () => { asked.splice(0, asked.length, ...await app.evaluate(() => (globalThis as { savedAs?: string[] }).savedAs ?? [])); return asked.map((path) => basename(path)); }).toEqual(["run.sh.txt"]);
    await pane(page).getByRole("button", { name: "More file actions" }).click();
    await page.getByRole("menuitem", { name: "Copy path" }).click();
    await expect.poll(() => app.evaluate(({ clipboard }) => clipboard.readText())).toMatch(/run\.sh$/);

    // An HTML page draws in a sandboxed frame; code is coloured.
    await openLink(page, "page.html");
    const frame = pane(page).locator('iframe[title="Preview of page.html"]');
    await expect(frame).toHaveAttribute("sandbox", "");
    await expect(page.frameLocator('iframe[title="Preview of page.html"]').getByRole("heading", { name: "Hi" })).toBeVisible();
    await pane(page).getByRole("button", { name: "Source" }).click();
    await expect(pane(page).locator("code.hljs").first()).toContainText("<h1>");
    await openLink(page, "a.ts");
    await expect(pane(page).locator(".hljs-keyword").first()).toHaveText("const");

    // A PDF a page at a time; Find goes to the page with the match.
    await openLink(page, "two.pdf");
    await expect(pane(page).getByText("Page 1 of 2")).toBeVisible();
    await expect(pane(page).locator(".files-pdf-text")).toHaveText("First page");
    await pane(page).getByRole("searchbox", { name: "Find in document" }).fill("Second");
    await expect(pane(page).getByText("1 of 1", { exact: true })).toBeVisible();
    await expect(pane(page).getByText("Page 2 of 2")).toBeVisible();
    await expect(pane(page).locator("mark[data-current]")).toHaveText("Second");

    // A comment on selected words, found again or reported gone when the file changes.
    await openLink(page, "hello.md");
    const draft = pane(page).getByText("First draft of the plan.");
    await draft.click();
    await draft.evaluate((element) => {
      const text = element.firstChild!;
      const range = document.createRange();
      range.setStart(text, 0); range.setEnd(text, "First draft".length);
      const selection = window.getSelection()!;
      selection.removeAllRanges(); selection.addRange(range);
    });
    await page.keyboard.press(process.platform === "darwin" ? "Meta+Shift+C" : "Control+Shift+C");
    const form = pane(page).getByRole("region", { name: "Comments" });
    await expect(form.getByText("Passage", { exact: true })).toBeVisible();
    await expect(form.locator("blockquote")).toHaveText("First draft");
    await form.getByRole("textbox", { name: "Comment" }).fill("Call it the plan");
    await form.getByRole("button", { name: "Add comment" }).click();
    await expect(form.locator("article blockquote")).toHaveText("First draft");
    await expect(form.getByText("No longer in the file")).toHaveCount(0);
    await writeFile(join(folder, "hello.md"), "# Hello\n\nThe plan.\n");
    await page.getByRole("button", { name: "Close preview" }).click();
    await openLink(page, "hello.md");
    await expect(pane(page).getByRole("region", { name: "Comments" }).getByText("No longer in the file")).toBeVisible();

    // A key outside the folder: where it is, and a refusal instead of Open.
    await openLink(page, "~/.ssh/id_rsa");
    const outside = pane(page).getByRole("region", { name: "File outside this chat's folder" });
    await expect(outside.getByRole("note")).toHaveText("This file may hold keys, passwords or a browser's saved data, so it is not opened here.");
    await expect(outside.getByRole("button", { name: "Open" })).toHaveCount(0);
    await expect(outside.getByRole("button", { name: "Save this file" })).toHaveCount(0);
  });
});
