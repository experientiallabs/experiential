import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { withCrew } from "./crew-chat-helpers.js";

const shotDir = process.env.CREW_SHOTS;
async function shot(page: Page, name: string) {
  if (!shotDir) return;
  await mkdir(shotDir, { recursive: true });
  await page.screenshot({ path: `${shotDir}/${name}.png` });
}

/** The next file the main process's open dialog "picks"; null cancels it. */
async function nextPick(app: ElectronApplication, path: string | null) {
  await app.evaluate(({ dialog }, picked) => {
    dialog.showOpenDialog = (async () => picked ? { canceled: false, filePaths: [picked] } : { canceled: true, filePaths: [] }) as typeof dialog.showOpenDialog;
  }, path);
}

async function reviewFrom(page: Page) {
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await page.getByRole("menuitem", { name: /Review security reports/ }).click();
}

test("Crew report review: a picked before/after report pair is compared locally and shown with its scope, never as safe", async () => {
  await withCrew(async (page, gateway, app) => {
    const folder = join(tmpdir(), `report-review-${process.pid}-${Date.now()}`);
    await mkdir(folder, { recursive: true });
    const sarif = JSON.parse(await readFile(resolve("../examples/cyber-pr/sarif-input.json"), "utf8"));
    sarif.checks[0].head.runs[0].tool.driver.rules[0].helpUri = "https://example.invalid/help";
    const pair = join(folder, "pr-reports.json");
    await writeFile(pair, JSON.stringify(sarif));
    const quiet = join(folder, "quiet.json");
    await writeFile(quiet, JSON.stringify({ ...sarif, changes: [{ path: "atlas/key.txt", start: 1, end: 2 }] }));
    const broken = join(folder, "broken.json");
    await writeFile(broken, JSON.stringify(sarif).replace('"complete":true', '"complete":true,"complete":true'));
    const completions = gateway.completions().length;

    // Cancelling the picker reads nothing and opens nothing.
    await nextPick(app, null);
    await reviewFrom(page);
    await expect(page.locator(".crew-toast").last()).toContainText("No file chosen. Nothing was read.");
    await expect(page.locator(".report-review")).toHaveCount(0);

    // New findings: the confirmed one on a changed line, the ambiguous one, the scope and what is not checked.
    await nextPick(app, pair);
    await reviewFrom(page);
    const pane = page.locator(".report-review");
    await expect(pane).toHaveAttribute("data-kind", "findings");
    await expect(pane.getByRole("heading", { level: 2 })).toHaveText("1 new finding on changed lines");
    await expect(pane).toContainText("atlas/key.txt:10");
    await expect(pane).toContainText("atlas-policy / map-label");
    await expect(pane).toContainText("Up to 1 finding may be new");
    await expect(pane).toContainText("Checks: atlas-policy");
    await expect(pane).toContainText("3 changed lines in 1 file");
    await expect(pane).toContainText("Lines outside the changes");
    await expect(pane).toContainText("Read on this computer. Nothing was sent.");
    await expect(pane).not.toContainText(/ridge symbol|example\.invalid/);
    await expect(pane.locator("a")).toHaveCount(0);
    await shot(page, "report-review-findings");

    // Zero findings within the scope: stated with the scope, never as safe or clean.
    await nextPick(app, quiet);
    await page.getByRole("button", { name: "Choose another file" }).click();
    await expect(pane).toHaveAttribute("data-kind", "none");
    await expect(pane.getByRole("heading", { level: 2 })).toHaveText("No confirmed new findings in this scope");
    await expect(pane).toContainText("2 changed lines in 1 file");
    await expect(pane).not.toContainText(/\b(safe|clean|secure)\b/i);
    await shot(page, "report-review-none");

    // A file with a repeated field is refused, and the missing coverage is said.
    await nextPick(app, broken);
    await page.getByRole("button", { name: "Choose another file" }).click();
    await expect(pane).toHaveAttribute("data-kind", "invalid");
    await expect(pane).toContainText("repeats a field name");
    await expect(pane).toContainText("Coverage is missing, so nothing was compared.");
    await shot(page, "report-review-invalid");

    expect(gateway.completions()).toHaveLength(completions);
  });
});
