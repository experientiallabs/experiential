import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { makeZip } from "../src/main/crew-features/files.fixture.js";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { botNamed, idle, row, send, withCrew } from "./crew-knowledge-helpers.js";

const finder = (page: Page) => page.getByRole("region", { name: "Skill Finder" });
const finderRow = (page: Page, title: string) => finder(page).getByRole("row").filter({ hasText: title });
const toast = (page: Page, text: string | RegExp) => page.getByRole("status").filter({ hasText: text });
async function openFinder(page: Page) {
  await openWorkspaceEntry(page, "Skill Finder");
  await expect(finder(page)).toBeVisible();
}
async function show(page: Page, name: string) {
  await finder(page).getByRole("button", { name: /^Show: / }).click();
  await page.getByRole("menuitemcheckbox", { name, exact: true }).click();
  await expect(finder(page).getByRole("button", { name: `Show: ${name}` })).toBeVisible();
}
async function addMenu(page: Page, item: string) {
  await finder(page).getByRole("button", { name: "Add", exact: true }).click();
  await page.getByRole("menuitem", { name: item, exact: true }).click();
}
async function pick(app: ElectronApplication, paths: string[]) {
  await app.evaluate(({ dialog }, chosen) => { dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: chosen })) as never; }, paths);
}
const plugin = (name: string, extra: Record<string, string> = {}) => makeZip({
  ".claude-plugin/plugin.json": JSON.stringify({ name, version: "1.0.0" }),
  [`skills/${name}-notes/SKILL.md`]: `---\nname: ${name}-notes\ndescription: Take ${name} notes.\n---\n\nWrite ${name} notes.`, ...extra });

test("Show in folder reveals a library skill where the app keeps it", async () => {
  await withCrew(async ({ app, page, root }) => {
    await page.evaluate(() => window.desktop.crew.invoke("skills", "create", "library", { name: "field-notes", description: "Write field notes.", instructions: "Three dated lines." }));
    await app.evaluate(({ shell }) => { const g = globalThis as { revealed?: string[] }; g.revealed = []; shell.showItemInFolder = (path: string) => { g.revealed!.push(path); }; });
    await openFinder(page);
    await show(page, "Library");
    await finderRow(page, "Field notes").click({ button: "right" });
    await page.getByRole("menuitem", { name: "Show in folder" }).click();
    await expect.poll(() => app.evaluate(() => (globalThis as { revealed?: string[] }).revealed)).toEqual([expect.stringContaining(join(root, "app"))]);
    expect((await app.evaluate(() => (globalThis as { revealed?: string[] }).revealed))![0]).toMatch(/field-notes/);
  });
});

test("plugin reviews list commands and what is not added, queue one after another, and a bot can stop using a plugin", async () => {
  const source = await mkdtemp(join(tmpdir(), "exp-desktop-plugins-"));
  try {
    await withCrew(async ({ app, page, gateway }) => {
      await writeFile(join(source, "alpha.zip"), plugin("alpha", { "commands/tidy.md": "---\ndescription: Tidy the draft.\n---\n\nTidy it.", "agents/helper.md": "An agent.", ".mcp.json": "{}" }));
      await writeFile(join(source, "beta.zip"), plugin("beta"));
      await openFinder(page);
      await show(page, "Library");
      await pick(app, [join(source, "alpha.zip"), join(source, "beta.zip")]);
      await addMenu(page, "Import files or archives...");
      const alpha = page.getByRole("dialog", { name: "Add the plugin alpha 1.0.0?" });
      await expect(alpha).toBeVisible();
      await expect(alpha.getByRole("group", { name: "Commands: only a person runs these, as /name" }).getByRole("checkbox", { name: "/tidy" })).toBeChecked();
      const notAdded = alpha.getByRole("group", { name: "Not added: bots can't use these yet" });
      await expect(notAdded).toContainText("Agents: agents/helper.md");
      await expect(notAdded).toContainText("MCP servers: .mcp.json");
      await expect(alpha).toContainText("1 more plugin waits for review.");
      await alpha.getByRole("button", { name: "Add 2 skills" }).click();
      const beta = page.getByRole("dialog", { name: "Add the plugin beta 1.0.0?" });
      await expect(beta).toBeVisible();
      await beta.getByRole("button", { name: "Add 1 skill" }).click();
      await expect(finderRow(page, "Beta notes")).toBeVisible();

      // Turned on in the library, then off for Nova only from the inspector's plugin box.
      await page.evaluate(() => window.desktop.crew.invoke("skills", "setOn", "library/alpha-notes", true, { reviewed: true }));
      await show(page, "Nova");
      await finderRow(page, "Alpha notes").dblclick();
      const inspector = finder(page).getByRole("complementary");
      await expect(inspector).toContainText("Skills: 2.");
      const use = inspector.getByRole("switch", { name: "Use this plugin with Nova" });
      await expect(use).toBeChecked();
      await use.click();
      await expect(use).not.toBeChecked();
      await page.keyboard.press("Escape");
      await page.keyboard.press("Escape");
      await row(page, "Nova").click();
      gateway.script([{ text: "Hello." }]);
      await send(page, "Hi");
      await expect(page.getByText("Hello.")).toBeVisible({ timeout: 30_000 });
      const system = JSON.stringify(gateway.completions().at(-1)!.messages);
      expect(system).not.toContain("alpha-notes");
    });
  } finally { await rm(source, { recursive: true, force: true }); }
});

test("files dropped on an open skill become its files; scripts are left out", async () => {
  await withCrew(async ({ page }) => {
    const nova = await botNamed(page, "Nova");
    await page.evaluate((id) => window.desktop.crew.invoke("skills", "create", `bot:${id}`, { name: "release-notes", description: "Write release notes.", instructions: "Group by area." }), nova.id);
    await openFinder(page);
    await show(page, "Nova");
    await finderRow(page, "Release notes").dblclick();
    const inspector = finder(page).getByRole("complementary");
    await inspector.evaluate((element) => {
      const transfer = new DataTransfer();
      transfer.items.add(new File(["Keep it short."], "style.md", { type: "text/markdown" }));
      transfer.items.add(new File(["echo hi"], "run.sh", { type: "text/x-sh" }));
      element.dispatchEvent(new DragEvent("dragover", { bubbles: true, cancelable: true, dataTransfer: transfer }));
      element.dispatchEvent(new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: transfer }));
    });
    await expect(toast(page, "Added style.md to Release notes.")).toBeVisible();
    await expect(toast(page, /Left out run\.sh/)).toBeVisible();
    await expect(inspector.getByRole("button", { name: "style.md", exact: true })).toBeVisible();
    expect((await page.evaluate((id) => window.desktop.crew.invoke("skills", "read", `bot:${id}/release-notes`), nova.id) as { files: { path: string }[] }).files.map((file) => file.path)).toEqual(["SKILL.md", "style.md"]);
  });
});

test("propose_profile changes when a bot notifies the person and whether its replies are spoken, after Allow", async () => {
  await withCrew(async ({ page, gateway }) => {
    await row(page, "Nova").click();
    gateway.script([{ calls: [{ name: "propose_profile", arguments: { notifications: "needs-you", speak_replies: true, reason: "The person asked for quieter notices." } }] }, { text: "Asked for it." }]);
    await send(page, "Only notify me when you need me, and read your replies aloud");
    const review = page.getByRole("region", { name: "Tool approval" });
    await review.getByRole("button", { name: /^Allow/ }).first().click({ timeout: 30_000 });
    await expect(page.getByText("Asked for it.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const nova = await botNamed(page, "Nova");
    expect(nova.extensions.shell).toMatchObject({ notify: "needs-you" });
    expect(nova.extensions.voice).toMatchObject({ readAloud: true });
  });
});
