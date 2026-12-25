/** A cloud bot's Files in Crew: the panel's Files tab loads only when chosen, and a tool's file path opens it at that file. */
import { expect, test, type Page } from "@playwright/test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { agentNamed, answerSave, chat, fileCalls, fileToolScript, panel, sendCloud, withCloud } from "./cloud-helpers.js";
import { newFromMenu, starterCrew } from "./crew-helpers.js";

const NAME = "Night owl";
const TODAY = "# Today\nShip the release notes.\n";

async function cloudBot(page: Page): Promise<void> {
  await starterCrew(page);
  await newFromMenu(page, "New cloud bot…");
  const dialog = page.getByRole("dialog", { name: "New cloud bot" });
  await dialog.getByLabel("Name").fill(NAME);
  await dialog.getByRole("button", { name: "Create" }).click();
  await expect(chat(page).getByTestId("cloud-empty")).toHaveText(NAME);
}

test("Crew Files: the panel's Files tab reads nothing until chosen, then browses, previews and downloads", async () => {
  const downloads = await mkdtemp(join(tmpdir(), "exp-cloud-downloads-"));
  try {
    await withCloud({ variant: "crew" }, async ({ app, page, cloud }) => {
      await cloudBot(page);
      const agentId = agentNamed(cloud, NAME).agentId;
      cloud.setFiles(agentId, { "README.md": "Hello from the cloud.\n", "notes/today.md": TODAY });
      const view = panel(page);
      await expect(view.getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");
      await page.waitForTimeout(800);
      expect(fileCalls(cloud, agentId)).toEqual([]);
      expect(cloud.wakes.filter((wake) => wake.reason === "files")).toEqual([]);

      await view.getByRole("tab", { name: "Files" }).click();
      const files = view.getByTestId("cloud-files");
      await expect(files.locator('[data-entry="README.md"]')).toBeVisible();
      await expect(files.locator('[data-entry="notes"]')).toBeVisible();
      expect(cloud.wakes.filter((wake) => wake.agentId === agentId && wake.reason === "files")).toHaveLength(1);
      await files.locator('[data-entry="notes"]').getByRole("button").first().click();
      await files.locator('[data-entry="notes/today.md"]').getByRole("button").first().click();
      await expect(files.getByTestId("cloud-file-preview")).toHaveText(TODAY.trim());
      const target = join(downloads, "today.md");
      await answerSave(app, target);
      await files.getByRole("button", { name: "Download today.md" }).click();
      await expect.poll(() => readFile(target, "utf8").catch(() => "")).toBe(TODAY);
      await files.getByRole("button", { name: "Back to files" }).click();
      await expect(files.getByRole("navigation", { name: "Folder" }).getByRole("button", { name: "notes" })).toHaveAttribute("aria-current", "page");
      // Back to Overview and Files again: the same view.
      await view.getByRole("tab", { name: "Overview" }).click();
      await expect(view.getByTestId("cloud-files")).toHaveCount(0);
      await view.getByRole("tab", { name: "Files" }).click();
      await expect(view.getByTestId("cloud-files").locator("[data-entry]").first()).toBeVisible();
    });
  } finally { await rm(downloads, { recursive: true, force: true }); }
});

test("Crew Files: a finished tool step's file path opens the panel's Files tab at that file", async () => {
  await withCloud({ variant: "crew" }, async ({ page, cloud }) => {
    await cloudBot(page);
    const agentId = agentNamed(cloud, NAME).agentId;
    cloud.setFiles(agentId, { "README.md": "Hello from the cloud.\n", "notes/today.md": TODAY });
    cloud.scriptNextRun(agentId, fileToolScript(agentId));
    await sendCloud(page, "Write today's notes");
    await expect(chat(page).getByText("Notes written.")).toBeVisible({ timeout: 15_000 });
    expect(fileCalls(cloud, agentId)).toEqual([]);
    await chat(page).getByText("Work completed").click();
    await chat(page).locator(".tool-step-file").filter({ hasText: "today.md" }).click();
    const view = panel(page);
    await expect(view.getByRole("tab", { name: "Files" })).toHaveAttribute("aria-selected", "true");
    await expect(view.getByTestId("cloud-files")).toHaveAttribute("data-file", "notes/today.md");
    await expect(view.getByTestId("cloud-file-preview")).toHaveText(TODAY.trim());
    // While Files shows, another path opens that file.
    await chat(page).locator(".tool-step-file").filter({ hasText: "README.md" }).click();
    await expect(view.getByTestId("cloud-files")).toHaveAttribute("data-file", "README.md");
    await expect(view.getByTestId("cloud-file-preview")).toHaveText("Hello from the cloud.");
  });
});
