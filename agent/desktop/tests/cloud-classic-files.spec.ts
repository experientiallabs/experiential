/** A classic cloud session's Files: nothing loads until asked, browsing, previews, downloads, a tool's path, and refusals. */
import { expect, test, type Locator, type Page } from "@playwright/test";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  agentNamed, answerSave, chat, cloudMenuItem, createAgent, fileCalls, fileToolScript, PNG, sendCloud, withCloud,
} from "./cloud-helpers.js";
import type { FakeCloudAgents } from "../../src/testing/fake-cloud-agents.js";

const NAME = "Digest";
const id = (cloud: FakeCloudAgents) => agentNamed(cloud, NAME).agentId;
const TODAY = "# Today\nShip the release notes.\n";
const workspace = (cloud: FakeCloudAgents) => cloud.setFiles(id(cloud), {
  "README.md": "Hello from the cloud.\n", "logo.png": PNG, "notes/today.md": TODAY, "notes/old.md": "old\n", "data/": "",
});
const digest = async (cloud: FakeCloudAgents) => { await createAgent(cloud, { name: NAME }); workspace(cloud); };
const sheet = (page: Page) => page.getByRole("dialog", { name: `Files of ${NAME}` });
const files = (page: Page) => sheet(page).getByTestId("cloud-files");
const row = (scope: Locator, path: string) => scope.locator(`[data-entry="${path}"]`);

async function open(page: Page): Promise<void> {
  await page.getByTestId("cloud-sidebar").getByRole("button", { name: new RegExp(`^${NAME}, cloud session`) }).click();
  await expect(chat(page).getByTestId("cloud-empty")).toHaveText(NAME);
}

test("classic Files: nothing is read until Files is chosen; then browse, preview text and an image, and download", async () => {
  const downloads = await mkdtemp(join(tmpdir(), "exp-cloud-downloads-"));
  try {
    await withCloud({ variant: "classic", before: digest }, async ({ app, page, cloud }) => {
      await open(page);
      // Opening the chat (and waiting a moment) asks nothing of the machine's files and wakes nothing.
      await expect.poll(() => cloud.calls("GET", `/api/cloud-agents/${id(cloud)}/history`).length).toBeGreaterThan(0);
      await page.waitForTimeout(800);
      expect(fileCalls(cloud, id(cloud))).toEqual([]);
      expect(cloud.wakes.filter((wake) => wake.reason === "files")).toEqual([]);

      await cloudMenuItem(page, NAME, "Files…");
      await expect(sheet(page)).toBeVisible();
      const where = files(page).getByRole("navigation", { name: "Folder" });
      await expect(where.getByRole("button", { name: "Workspace" })).toHaveAttribute("aria-current", "page");
      await expect(files(page).locator("[data-entry]")).toHaveCount(4);
      await expect(files(page).locator("[data-entry]").evaluateAll((rows) => rows.map((entry) => entry.getAttribute("data-entry")))).resolves
        .toEqual(expect.arrayContaining(["README.md", "logo.png", "notes", "data"]));
      expect(fileCalls(cloud, id(cloud)).length).toBeGreaterThan(0);
      expect(cloud.wakes.filter((wake) => wake.agentId === id(cloud) && wake.reason === "files")).toHaveLength(1);

      // Into a folder and back through the breadcrumb.
      await row(files(page), "notes").getByRole("button").first().click();
      await expect(where.getByRole("button", { name: "notes" })).toHaveAttribute("aria-current", "page");
      await expect(files(page).locator("[data-entry]")).toHaveCount(2);
      expect(fileCalls(cloud, id(cloud)).at(-1)!.query.dir).toBe("notes");

      // A text file opens its preview; Back returns to the list.
      await row(files(page), "notes/today.md").getByRole("button").first().click();
      const preview = files(page).getByTestId("cloud-file-preview");
      await expect(preview).toHaveText(TODAY.trim());
      await expect(files(page)).toHaveAttribute("data-file", "notes/today.md");
      await files(page).getByRole("button", { name: "Back to files" }).click();
      await expect(files(page).locator("[data-entry]")).toHaveCount(2);
      await where.getByRole("button", { name: "Workspace" }).click();
      await expect(files(page).locator("[data-entry]")).toHaveCount(4);

      // A picture previews as an image.
      await row(files(page), "logo.png").getByRole("button").first().click();
      await expect(files(page).getByTestId("cloud-file-preview").getByRole("img", { name: "logo.png" })).toHaveAttribute("src", /^data:image\/png;base64,/);

      // Download from the preview bar: the bytes land where the save dialog said.
      const logo = join(downloads, "logo.png");
      await answerSave(app, logo);
      await files(page).getByRole("button", { name: "Download logo.png" }).click();
      await expect.poll(() => readFile(logo).then((bytes) => bytes.equals(PNG), () => false)).toBe(true);
      await files(page).getByRole("button", { name: "Back to files" }).click();

      // Download from a row.
      const readme = join(downloads, "README.md");
      await answerSave(app, readme);
      await row(files(page), "README.md").getByRole("button", { name: "Download README.md" }).click();
      await expect.poll(() => readFile(readme, "utf8").catch(() => "")).toBe("Hello from the cloud.\n");

      // A copy that does not match its checksum is never written.
      const bad = join(downloads, "README-bad.md");
      await answerSave(app, bad);
      cloud.corruptNextDownload(id(cloud));
      await row(files(page), "README.md").getByRole("button", { name: "Download README.md" }).click();
      const line = files(page).getByRole("alert");
      await expect(line).toContainText("The download did not match its checksum.");
      await expect(line.getByRole("button", { name: "Try again" })).toBeVisible();
      await expect(readFile(bad)).rejects.toThrow();
      // The next download is a good copy.
      await row(files(page), "README.md").getByRole("button", { name: "Download README.md" }).click();
      await expect.poll(() => readFile(bad, "utf8").catch(() => "")).toBe("Hello from the cloud.\n");

      // Closing the sheet keeps the chat.
      await page.keyboard.press("Escape");
      await expect(sheet(page)).toHaveCount(0);
      await expect(chat(page)).toBeVisible();
    });
  } finally { await rm(downloads, { recursive: true, force: true }); }
});

test("classic Files: a finished write or edit step's path opens Files at that file", async () => {
  await withCloud({ variant: "classic", before: digest }, async ({ page, cloud }) => {
    await open(page);
    cloud.scriptNextRun(id(cloud), fileToolScript(id(cloud)));
    await sendCloud(page, "Write today's notes");
    await expect(chat(page).getByText("Notes written.")).toBeVisible({ timeout: 15_000 });
    // The transcript does not read any file by itself.
    expect(fileCalls(cloud, id(cloud))).toEqual([]);
    // The finished turn's steps are folded: open them, then the path.
    await chat(page).getByText("Work completed").click();
    const paths = chat(page).locator(".tool-step-file");
    // Inside the agent's workspace root: clickable; /tmp/scratch.txt (outside it) stays plain text.
    await expect(paths).toHaveCount(2);
    await expect(chat(page).locator(".tool-step-target").filter({ hasText: "/tmp/scratch.txt" })).toHaveCount(1);
    await expect(paths.filter({ hasText: "/tmp/scratch.txt" })).toHaveCount(0);
    await paths.filter({ hasText: "today.md" }).click();
    await expect(sheet(page)).toBeVisible();
    await expect(files(page)).toHaveAttribute("data-file", "notes/today.md");
    await expect(files(page).getByTestId("cloud-file-preview")).toHaveText(TODAY.trim());
    await files(page).getByRole("button", { name: "Back to files" }).click();
    // Back lands in the file's folder.
    await expect(files(page).getByRole("navigation", { name: "Folder" }).getByRole("button", { name: "notes" })).toHaveAttribute("aria-current", "page");
    await page.keyboard.press("Escape");
    await expect(sheet(page)).toHaveCount(0);
    // The edit step's `file_path` opens README.md.
    await paths.filter({ hasText: "README.md" }).click();
    await expect(files(page)).toHaveAttribute("data-file", "README.md");
    await expect(files(page).getByTestId("cloud-file-preview")).toHaveText("Hello from the cloud.");
  });
});

test("classic Files: a finished turn's files card lists what it wrote, outside the folded steps, and opens Files at a file", async () => {
  await withCloud({ variant: "classic", before: digest }, async ({ page, cloud }) => {
    await open(page);
    cloud.scriptNextRun(id(cloud), fileToolScript(id(cloud)));
    await sendCloud(page, "Write today's notes");
    await expect(chat(page).getByText("Notes written.")).toBeVisible({ timeout: 15_000 });
    const card = chat(page).locator(".crew-turn-files");
    await expect(card.first()).toBeVisible();
    // The steps stay folded; the card is not inside them.
    for (const path of await chat(page).locator(".tool-step-file").all()) await expect(path).toBeHidden();
    await expect(card.first().locator(".crew-turn-file")).toHaveCount(2);
    // No folder to show a cloud file in, and nothing read until a file is opened.
    await expect(card.first().getByRole("button", { name: /Show .* in folder/ })).toHaveCount(0);
    expect(fileCalls(cloud, id(cloud))).toEqual([]);
    await card.first().locator(".crew-turn-file-name", { hasText: "today.md" }).click();
    await expect(sheet(page)).toBeVisible();
    await expect(files(page)).toHaveAttribute("data-file", "notes/today.md");
    await expect(files(page).getByTestId("cloud-file-preview")).toHaveText(TODAY.trim());
  });
});

test("classic Files: each refusal says what happened, with Try again where trying again can help", async () => {
  await withCloud({ variant: "classic", before: async (cloud) => {
    await digest(cloud);
    cloud.setFiles(id(cloud), { "README.md": "Hello\n", "notes/today.md": TODAY, "big.bin": "x", "linked/": "", "a/": "", "b/": "", "c/": "" });
    cloud.setFileSize(id(cloud), "big.bin", 30 * 1024 * 1024);
    cloud.setOutsideWorkspace(id(cloud), ["linked"]);
    cloud.setAgentState(id(cloud), { hostOnline: false });
  } }, async ({ page, cloud }) => {
    await open(page);
    await cloudMenuItem(page, NAME, "Files…");
    const line = files(page).getByRole("alert");
    // The machine is not reporting: Try again once it is.
    await expect(line).toContainText("The cloud machine is not reporting right now.");
    cloud.setAgentState(id(cloud), { hostOnline: true });
    await line.getByRole("button", { name: "Try again" }).click();
    await expect(row(files(page), "README.md")).toBeVisible();
    await expect(line).toHaveCount(0);

    // A folder that leads outside the workspace: nothing to try again.
    await row(files(page), "linked").getByRole("button").first().click();
    await expect(line).toContainText("That path is outside the workspace.");
    await expect(line.getByRole("button", { name: "Try again" })).toHaveCount(0);
    await line.getByRole("button", { name: "Dismiss" }).click();
    await files(page).getByRole("navigation", { name: "Folder" }).getByRole("button", { name: "Workspace" }).click();

    // Over the size limit: said, no retry.
    await row(files(page), "big.bin").getByRole("button").first().click();
    await expect(line).toContainText("That file is over 25 MB, too large to download.");
    await expect(line.getByRole("button", { name: "Try again" })).toHaveCount(0);
    await files(page).getByRole("button", { name: "Back to files" }).click();

    // A file gone since the list was read.
    await expect(row(files(page), "README.md")).toBeVisible();
    cloud.setFiles(id(cloud), { "notes/today.md": TODAY, "a/": "", "b/": "", "c/": "" });
    await row(files(page), "README.md").getByRole("button").first().click();
    await expect(line).toContainText("That file is not there anymore.");
    await expect(line.getByRole("button", { name: "Try again" })).toBeVisible();
    await files(page).getByRole("button", { name: "Back to files" }).click();

    // The machine is busy, refuses, or times out: each with Try again, which then lists.
    for (const [status, code, text, folder] of [
      [429, "file_requests_busy", "Too many file requests at once.", "a"],
      [502, "host_refused", "The cloud machine could not read that file.", "b"],
      [504, "host_timeout", "The cloud machine did not answer in time.", "c"],
    ] as const) {
      await expect(row(files(page), folder)).toBeVisible();
      cloud.failNext("GET", `/api/cloud-agents/${id(cloud)}/files`, status, { error: text, code });
      await row(files(page), folder).getByRole("button").first().click();
      await expect(line).toContainText(text);
      await line.getByRole("button", { name: "Try again" }).click();
      await expect(line).toHaveCount(0);
      await expect(files(page).getByText("No files yet")).toBeVisible();
      await files(page).getByRole("navigation", { name: "Folder" }).getByRole("button", { name: "Workspace" }).click();
    }
  });
});

test("classic Files: Files… on a sidebar row whose chat is closed opens that chat with its Files", async () => {
  await withCloud({ variant: "classic", before: digest }, async ({ page, cloud }) => {
    await expect(page.getByTestId("cloud-sidebar").getByRole("button", { name: new RegExp(`^${NAME}, cloud session`) })).toBeVisible();
    await expect(chat(page)).toHaveCount(0);
    await page.getByTestId("cloud-sidebar").getByRole("button", { name: `Actions for ${NAME}` }).click();
    await page.getByRole("menuitem", { name: "Files…" }).click();
    await expect(chat(page)).toBeVisible();
    await expect(sheet(page)).toBeVisible();
    await expect(files(page).locator("[data-entry]")).toHaveCount(4);
    // Closing the sheet and coming back to the chat does not open it again.
    await sheet(page).getByRole("button", { name: /close/i }).first().click();
    await expect(sheet(page)).toHaveCount(0);
    expect(fileCalls(cloud, id(cloud)).length).toBeGreaterThan(0);
  });
});
