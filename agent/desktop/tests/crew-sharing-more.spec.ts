import { expect, test, type ElectronApplication } from "@playwright/test";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { clearClipboard, clipboard, invoke, sidebar, withAutoApp } from "./crew-auto-helpers.js";

test.setTimeout(180_000);
const toolResults = (body: unknown) => JSON.stringify((body as { messages: { role: string; content: unknown }[] }).messages.filter((message) => message.role === "tool"));
const saveTo = (app: ElectronApplication, path: string) => app.evaluate(({ dialog }, file) => {
  dialog.showSaveDialog = (async () => ({ canceled: false, filePath: file })) as unknown as typeof dialog.showSaveDialog;
}, path);

test("Crew sharing: + > Templates… opens the one Templates page with the bundled teams, and a lead's list_team_library names them (GP-43)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    await sidebar(page).getByRole("button", { name: "New", exact: true }).click();
    await page.getByRole("menuitem", { name: "Templates…" }).click();
    await expect(page.getByRole("region", { name: "Templates", exact: true }).getByRole("button", { name: /^Research desk:/ })).toBeVisible();
    await page.keyboard.press("Escape");

    gateway.script([{ calls: [{ name: "list_team_library", arguments: {} }] }, { text: "Here is the library." }]);
    await sidebar(page).getByRole("button", { name: /^Launch team\b/ }).first().click();
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("What ready-made teams are there?");
    await input.press("Enter");
    await expect(page.getByText("Here is the library.")).toBeVisible({ timeout: 30_000 });
    const listed = toolResults(gateway.completions().at(-1));
    expect(listed).toContain("Research desk");
    expect(listed).toContain("Teams (the user installs one from + > Templates)");
  });
});

test("Crew sharing: Copy conversation as Markdown puts the transcript, tool outputs fenced, on the clipboard (GP-43)", async () => {
  await withAutoApp(async ({ app, page, gateway }) => {
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script([{ calls: [{ name: "write", arguments: { path: "note.md", content: "hello" } }] }, { text: "Wrote the note." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Write a note");
    await input.press("Enter");
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow for this chat" }).click({ timeout: 30_000 });
    await expect(page.getByText("Wrote the note.")).toBeVisible({ timeout: 30_000 });
    await clearClipboard(app);
    await sidebar(page).getByRole("button", { name: "Nova actions", exact: true }).click();
    await page.getByRole("menuitem", { name: "More", exact: true }).click();
    await page.getByRole("menuitem", { name: "Share and save", exact: true }).click();
    await page.getByRole("menuitem", { name: "Copy conversation as Markdown" }).click();
    await expect.poll(() => clipboard(app)).toContain("# Nova");
    const text = await clipboard(app);
    expect(text).toContain("Wrote the note.");
    expect(text).toMatch(/\*\*write\*\*\n\n```+text\n/);
  });
});

test("Crew sharing: an export card whose save fails says why with Try again, which then saves (GP-43)", async () => {
  await withAutoApp(async ({ app, page, gateway, root }) => {
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script([{ calls: [{ name: "crew_share", arguments: { action: "export", what: "me" } }] }, { text: "Here is my Crew file." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Export yourself");
    await input.press("Enter");
    const card = page.getByRole("region", { name: "Crew file Nova" });
    await expect(card).toContainText("Not saved yet", { timeout: 30_000 });
    // The chosen folder does not exist: the save fails on the card.
    await saveTo(app, join(root, "missing-folder", "nova.crew.md"));
    await card.getByRole("button", { name: "Save file…" }).click();
    await expect(card.getByRole("alert")).toBeVisible();
    const good = join(root, "nova.crew.md");
    await saveTo(app, good);
    await card.getByRole("alert").getByRole("button", { name: "Try again" }).click();
    await expect(card.getByRole("alert")).toHaveCount(0);
    await expect.poll(() => readFile(good, "utf8").catch(() => "")).toContain("Nova");
  });
});

test("Crew sharing: a skill's reference files travel in the Crew file, and the import review lists them (GP-43)", async () => {
  await withAutoApp(async ({ app, page, root }) => {
    const file = join(root, "pdf-desk.crew.md");
    const instructions = "Use the forms guide.\n\n<!-- file: reference.md -->\n# Reference\nField names.\n<!-- end file -->\n\n<!-- file: scripts/fill.py -->\nprint('fill')\n<!-- end file -->";
    await writeFile(file, ["---", "format: exp-crew", "version: 1", "kind: bot", "name: Paige", "bots:", "  - name: Paige", "    color: blue", "    skills:", "      - name: pdf-tools",
      "        description: Fill PDF forms.", "        instructions: |-", ...instructions.split("\n").map((line) => `          ${line}`), "---", ""].join("\n"));
    await app.evaluate(({ dialog }, path) => {
      dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [path] })) as unknown as typeof dialog.showOpenDialog;
    }, file);
    await sidebar(page).getByRole("button", { name: "New", exact: true }).click();
    await page.getByRole("menuitem", { name: "Import…" }).click();
    await page.getByRole("dialog", { name: "Import" }).getByRole("button", { name: /Crew file…/ }).click();
    const review = page.getByRole("dialog", { name: "Review Paige" });
    await expect(review.getByRole("region", { name: "Bots" })).toContainText("Skills: pdf-tools (with reference.md, scripts/fill.py)");
    await review.getByRole("button", { name: "Add bot" }).click();
    await page.getByRole("dialog", { name: "Added to your crew" }).getByRole("button", { name: "Open Paige" }).click();
    // The skill arrived with its files (it waits, off, until turned on).
    const paige = (await page.evaluate(() => window.desktop.crew.roster())).bots.find((bot) => bot.name === "Paige")!;
    const pending = await invoke(page, "share", "pendingSkills", paige.id);
    expect(JSON.stringify(pending)).toContain("<!-- file: scripts/fill.py -->");
  });
});
