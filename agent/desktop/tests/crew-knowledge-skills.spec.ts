import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { openBotSettings } from "./crew-profile-tabs.js";
import { idle, row, send, systemOf, withCrew } from "./crew-knowledge-helpers.js";

const skillMd = (name: string, description: string, body: string) => `---\nname: ${name}\ndescription: ${description}\n---\n\n${body}\n`;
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
/** Setup only: a department "Research" holding Orin, and library skills granted to it. */
async function researchGrants(page: Page, skills: string[]) {
  await page.evaluate(async (names) => {
    const orin = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Orin")!;
    await window.desktop.crew.invoke("departments", "create", "Research", [orin.id]);
    const listed = await window.desktop.crew.invoke("departments", "list") as { id: string; name: string }[] | { departments: { id: string; name: string }[] };
    const research = (Array.isArray(listed) ? listed : listed.departments).find((entry) => entry.name === "Research")!;
    for (const name of names) {
      await window.desktop.crew.invoke("skills", "create", "library", { name, description: `Do ${name}.`, instructions: `Steps for ${name}.` });
      await window.desktop.crew.invoke("skills", "setGrant", research.id, name, true);
    }
  }, skills);
}

test("a plugin folder imports as a plugin: its review lists the skills, they land off and name the plugin", async () => {
  const source = await mkdtemp(join(tmpdir(), "exp-desktop-plugin-"));
  try {
    await withCrew(async ({ app, page }) => {
      const folder = join(source, "writing");
      await mkdir(join(folder, ".claude-plugin"), { recursive: true });
      await writeFile(join(folder, ".claude-plugin", "plugin.json"), JSON.stringify({ name: "writing", version: "1.2.0" }));
      for (const name of ["draft-memo", "title-case"]) {
        await mkdir(join(folder, "skills", name), { recursive: true });
        await writeFile(join(folder, "skills", name, "SKILL.md"), skillMd(name, `The ${name} step.`, `Do ${name}.`));
      }
      await mkdir(join(folder, "agents"), { recursive: true });
      await writeFile(join(folder, "agents", "x.md"), "An agent.");
      await openFinder(page);
      await show(page, "Library");
      await pick(app, [folder]);
      await addMenu(page, "Import folder...");
      const review = page.getByRole("dialog", { name: "Add the plugin writing 1.2.0?" });
      await expect(review).toBeVisible();
      await expect(review.getByRole("checkbox")).toHaveCount(2);
      await review.getByRole("button", { name: "Add 2 skills" }).click();
      await expect(finderRow(page, "Draft memo")).toContainText("Needs review");
      await expect(finderRow(page, "Title case")).toContainText("Needs review");
      await finderRow(page, "Draft memo").dblclick();
      await expect(finder(page).getByRole("complementary")).toContainText("writing 1.2.0");
    });
  } finally { await rm(source, { recursive: true, force: true }); }
});

test("Take off this list beats a department grant, and the confirm names the skill's title", async () => {
  await withCrew(async ({ page, gateway }) => {
    await researchGrants(page, ["field-notes"]);
    await row(page, "Orin").click();
    await openBotSettings(page, "Skills");
    const library = page.getByRole("region", { name: "From the library" });
    await library.getByRole("button", { name: "Field notes actions" }).click();
    await page.getByRole("menuitem", { name: "Take off this list" }).click();
    await page.getByRole("alertdialog", { name: "Take Field notes off Orin?" }).getByRole("button", { name: "Take off" }).click();
    await expect(library.getByRole("button", { name: "View Field notes" })).toHaveCount(0);
    gateway.script([{ text: "Orin answers." }]);
    await send(page, "Hello Orin");
    await expect(page.getByText("Orin answers.")).toBeVisible({ timeout: 30_000 });
    expect(systemOf(gateway.completions().at(-1)!)).not.toContain("field-notes");
  });
});

test("Skill Finder keys: focus on open, Escape in search clears it, Delete in the inspector leaves the list alone", async () => {
  await withCrew(async ({ page }) => {
    await page.evaluate(async () => {
      for (const name of ["alpha-notes", "beta-report"]) await window.desktop.crew.invoke("skills", "create", "library", { name, description: `The ${name}.`, instructions: `Write ${name}.` });
    });
    await row(page, "Nova").click();
    await openFinder(page);
    const search = finder(page).getByRole("searchbox", { name: "Search skills" });
    await page.keyboard.press("ControlOrMeta+F");
    await expect(search).toBeFocused();
    // Once the skills have loaded, a new skill goes to the Library by name.
    await expect(finderRow(page, "Alpha notes")).toBeVisible();
    await page.locator(".skill-finder-body").focus();
    await page.keyboard.press("ControlOrMeta+N");
    const create = page.getByRole("dialog", { name: "New skill for Library" });
    await expect(create).toBeVisible();
    await create.getByRole("button", { name: "Cancel" }).click();

    await search.click();
    await search.fill("beta");
    await expect(finderRow(page, "Alpha notes")).toHaveCount(0);
    await search.press("Escape");
    await expect(search).toHaveValue("");
    await expect(finder(page)).toBeVisible();

    await finderRow(page, "Alpha notes").dblclick();
    const inspector = finder(page).getByRole("complementary");
    await inspector.getByRole("button", { name: "Edit", exact: true }).focus();
    await page.keyboard.press("Delete");
    await expect(page.getByRole("alertdialog")).toHaveCount(0);
    await expect(finderRow(page, "Alpha notes")).toBeVisible();

    // A single click shows a skill again after Close preview.
    await inspector.getByRole("button", { name: "Close preview" }).click();
    await expect(inspector).toHaveCount(0);
    await finderRow(page, "Beta report").click();
    await expect(finder(page).getByRole("complementary", { name: /Beta report details/ })).toBeVisible();
  });
});

test("a Finder row's switch takes a mouse click: a pasted skill opens its review", async () => {
  await withCrew(async ({ app, page }) => {
    // A narrow window: the inspector floats beside the list.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(900, 760));
    await openFinder(page);
    await show(page, "Nova");
    await addMenu(page, "Paste SKILL.md...");
    const paste = page.getByRole("dialog", { name: "Import from SKILL.md" });
    await paste.getByLabel("SKILL.md text").fill(skillMd("pasted-notes", "Pasted notes.", "Write the notes."));
    await paste.getByRole("button", { name: "Import", exact: true }).click();
    await finderRow(page, "Pasted notes").getByRole("switch", { name: "Enable Pasted notes" }).click();
    await expect(page.getByRole("dialog", { name: "Review Pasted notes before enabling" })).toBeVisible();
  });
});

test("Copy, paste, cut and duplicate skills with the Finder's keys", async () => {
  await withCrew(async ({ page }) => {
    await page.evaluate(async () => {
      for (const name of ["alpha-notes", "beta-report"]) await window.desktop.crew.invoke("skills", "create", "library", { name, description: `The ${name}.`, instructions: `Write ${name}.` });
    });
    await openFinder(page);
    await show(page, "Library");
    await finderRow(page, "Alpha notes").click();
    await page.keyboard.press("ControlOrMeta+C");
    await expect(toast(page, "Copied 1 skill.")).toBeVisible();
    await show(page, "Nova");
    await page.locator(".skill-finder-body").focus();
    await page.keyboard.press("ControlOrMeta+V");
    await expect(toast(page, /Copied Alpha notes to Nova/)).toBeVisible();
    await expect(finder(page).getByText("Only here")).toBeVisible();
    await show(page, "Library");
    await finderRow(page, "Beta report").click();
    await page.keyboard.press("ControlOrMeta+X");
    await expect(finderRow(page, "Beta report")).toHaveAttribute("data-cut", "");
    await page.keyboard.press("ControlOrMeta+D");
    await expect.poll(async () => (await page.evaluate(() => window.desktop.crew.invoke("skills", "snapshot", false)) as { items: { location: string; name: string }[] })
      .items.filter((item) => item.location === "library" && item.name.startsWith("beta-report")).length).toBe(2);
  });
});

test("Skill Finder All folders lists each place with its count; Enter opens a department's skills", async () => {
  await withCrew(async ({ page }) => {
    await researchGrants(page, ["field-notes", "site-visits"]);
    await openFinder(page);
    await show(page, "All folders");
    const folders = finder(page).getByRole("list", { name: "All folders" });
    await expect(folders.getByRole("button", { name: /^Library/ })).toBeVisible();
    const research = folders.getByRole("button", { name: /^Research/ });
    await expect(research).toContainText("2 items");
    await research.focus();
    await page.keyboard.press("Enter");
    await expect(finder(page).getByRole("button", { name: "Show: Research" })).toBeVisible();
    await expect(finderRow(page, "Field notes")).toBeVisible();
    await expect(finderRow(page, "Site visits")).toBeVisible();
  });
});

test("a bot's Skills section lists the built-ins once, each with Run; {input} in a skill takes the command's text", async () => {
  await withCrew(async ({ page, gateway }) => {
    await page.evaluate(() => window.desktop.crew.invoke("skills", "create", "library", { name: "sum-up", description: "Sum something up.", instructions: "Summarize {input} in one line." }));
    await row(page, "Nova").click();
    await openBotSettings(page, "Skills");
    const settings = page.locator("aside.crew-settings");
    await settings.getByRole("button", { name: /^Built-in/ }).click();
    await expect(settings.getByText("Charts", { exact: true })).toHaveCount(1);
    gateway.script([{ text: "Here is your chart." }]);
    await settings.getByRole("button", { name: "Run Charts" }).click();
    await expect(page.getByText("Here is your chart.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain('<skill name=\\"charts\\"');
    await idle(page);

    gateway.script([{ text: "Summed up." }]);
    await send(page, "/sum-up the release notes");
    await expect(page.getByText("Summed up.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("Summarize the release notes in one line.");
  });
});
