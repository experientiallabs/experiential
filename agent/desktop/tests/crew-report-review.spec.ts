import { expect, test, type ElectronApplication, type Locator, type Page } from "@playwright/test";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { idle, say, withCrew } from "./crew-chat-helpers.js";

const shotDir = process.env.CREW_SHOTS;
async function shot(page: Page, name: string) {
  if (!shotDir) return;
  await mkdir(shotDir, { recursive: true });
  await settled(page);
  await page.screenshot({ path: `${shotDir}/${name}.png` });
}

/** Waits for every running animation in the window to finish, so checks and captures see the settled frame. */
async function settled(page: Page) {
  await page.evaluate(async () => { await Promise.all(document.getAnimations().map((animation) => animation.finished.catch(() => {}))); });
}

/** The next file the main process's open dialog "picks": a path, null to cancel, or an error it throws. */
async function nextPick(app: ElectronApplication, pick: string | null | { error: string }) {
  await app.evaluate(({ dialog }, picked) => {
    dialog.showOpenDialog = (async () => {
      if (picked && typeof picked === "object") throw new Error(picked.error);
      return picked ? { canceled: false, filePaths: [picked] } : { canceled: true, filePaths: [] };
    }) as typeof dialog.showOpenDialog;
  }, pick);
}

async function reviewFrom(page: Page) {
  await page.getByRole("button", { name: "Add", exact: true }).click();
  await page.getByRole("menuitem", { name: /Review security reports/ }).click();
}

/** WCAG contrast of an element's settled text color on its own background, read through a canvas so any color syntax works. */
async function contrast(toast: Locator): Promise<number> {
  return toast.evaluate(async (element) => {
    await Promise.all(element.getAnimations().map((animation) => animation.finished.catch(() => {})));
    const style = getComputedStyle(element);
    const rgb = (color: string) => {
      const context = new OffscreenCanvas(1, 1).getContext("2d")!;
      context.fillStyle = color; context.fillRect(0, 0, 1, 1);
      return [...context.getImageData(0, 0, 1, 1).data.slice(0, 3)];
    };
    const luminance = (color: number[]) => {
      const [r, g, b] = color.map((value) => { const c = value / 255; return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; });
      return 0.2126 * r! + 0.7152 * g! + 0.0722 * b!;
    };
    const [a, b] = [luminance(rgb(style.color)), luminance(rgb(style.backgroundColor))].sort((x, y) => y - x);
    return (a! + 0.05) / (b! + 0.05);
  });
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
    const toast = () => page.locator(".ui-toast").last();

    // Cancelling the picker reads nothing and opens nothing.
    await nextPick(app, null);
    await reviewFrom(page);
    await expect(toast()).toContainText("No file chosen. Nothing was read.");
    await expect(page.locator(".report-review")).toHaveCount(0);

    // Mixed results: the confirmed finding and the additional possibly new one are named apart.
    await nextPick(app, pair);
    await reviewFrom(page);
    const pane = page.locator(".report-review");
    await expect(pane).toHaveAttribute("data-kind", "findings");
    await expect(pane.getByRole("heading", { level: 2 })).toHaveText("1 confirmed new finding on changed lines");
    await expect(pane).toContainText("atlas/key.txt:10");
    await expect(pane).toContainText("atlas-policy / map-label");
    await expect(pane).toContainText("Up to 1 additional finding may be new");
    await expect(pane).toContainText("Checks: atlas-policy");
    await expect(pane).toContainText("3 changed lines in 1 file");
    await expect(pane).toContainText("as the reports state (not verified)");
    await expect(pane).toContainText("Matching uses all baseline confidence levels.");
    await expect(pane).toContainText("Lines outside the changes");
    await expect(pane).toContainText("Read on this computer. Nothing was sent.");
    await expect(pane).not.toContainText(/ridge symbol|example\.invalid/);
    await expect(pane.locator("a")).toHaveCount(0);
    // One polite status announces the result.
    await expect(pane.getByRole("status")).toHaveText("pr-reports.json: 1 confirmed new finding on changed lines");
    await shot(page, "report-review-findings");

    // Cancelling with a result on screen says the result is the earlier one; the toast settles legible.
    await nextPick(app, null);
    await page.getByRole("button", { name: "Choose another file" }).click();
    await expect(toast()).toContainText("No file chosen. Previous result unchanged.");
    await expect(pane).toHaveAttribute("data-kind", "findings");
    expect(await contrast(toast())).toBeGreaterThanOrEqual(4.5);
    await shot(page, "report-review-cancelled-over-result");

    // Zero findings within the scope: stated with the scope, never as safe or clean; the status follows.
    await nextPick(app, quiet);
    await page.getByRole("button", { name: "Choose another file" }).click();
    await expect(pane).toHaveAttribute("data-kind", "none");
    await expect(pane.getByRole("heading", { level: 2 })).toHaveText("No confirmed new findings in this scope");
    await expect(pane.getByRole("status")).toHaveText("quiet.json: No confirmed new findings in this scope");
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

    // A failure's own text never reaches the window: a fixed line does.
    const marker = "MARKER-e2e-91c4";
    await nextPick(app, { error: `picker broke: ${marker}` });
    await page.getByRole("button", { name: "Choose another file" }).click();
    await expect(toast()).toContainText("The reports could not be reviewed. Try again.");
    expect(await page.content()).not.toContain(marker);

    expect(gateway.completions()).toHaveLength(completions);
  });
});

test("Crew report review: mixed results with the longest scope stay readable in a 780px window with the pane at its narrowest", async () => {
  await withCrew(async (page, _gateway, app) => {
    const folder = join(tmpdir(), `report-review-narrow-${process.pid}-${Date.now()}`);
    await mkdir(folder, { recursive: true });
    // Six new findings plus two copies of a baseline finding (one surely new, one maybe moved): five rows show, two stay in the reports.
    const finding = (fingerprint: string, line: number, path = "docs/guide/configuration-reference.md") =>
      ({ rule: "config-label-missing", fingerprint, path, line, confidence: "high" });
    const mixed = {
      complete: true, baseSha: "a".repeat(40), headSha: "b".repeat(40),
      changes: [{ path: "docs/guide/configuration-reference.md", start: 1, end: 40 }],
      checks: [{ name: "documentation-policy", fingerprintKind: "content",
        base: { complete: true, findings: [finding("moved", 30)] },
        head: { complete: true, findings: [finding("moved", 3), finding("moved", 4), ...[11, 12, 13, 14, 15, 16].map((line) => finding(`new-${line}`, line))] } }],
    };
    const file = join(folder, "release-candidate-security-reports.json");
    await writeFile(file, JSON.stringify(mixed));
    await app.evaluate(({ BrowserWindow }) => { const [window] = BrowserWindow.getAllWindows(); window!.setMinimumSize(780, 600); window!.setSize(780, 760); });
    await page.evaluate(() => localStorage.setItem("crew-side-pane-width:report-review", "1"));
    await nextPick(app, file);
    await reviewFrom(page);
    const pane = page.locator(".report-review");
    await expect(pane.getByRole("heading", { level: 2 })).toHaveText("7 confirmed new findings on changed lines");
    await expect(pane).toContainText("2 more in the original reports");
    await expect(pane).toContainText("Up to 1 additional finding may be new");
    await settled(page);
    expect(await page.evaluate(() => window.innerWidth)).toBeLessThanOrEqual(780);
    const aside = page.locator("aside[data-pane='report-review']");
    expect((await aside.boundingBox())!.width).toBeLessThanOrEqual(300);
    // Nothing scrolls sideways, every row fits, and the action stays on screen.
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    expect(await aside.evaluate((element) => element.scrollWidth <= element.clientWidth + 1)).toBe(true);
    expect(await pane.locator(".report-review-findings li, .report-review-section p, .report-review-headline").evaluateAll((rows) => rows.every((row) => row.scrollWidth <= row.clientWidth + 1))).toBe(true);
    const paneBox = (await aside.boundingBox())!;
    for (const row of await pane.locator(".report-review-findings li").all()) {
      const box = (await row.boundingBox())!;
      expect(box.x).toBeGreaterThanOrEqual(paneBox.x);
      expect(box.x + box.width).toBeLessThanOrEqual(paneBox.x + paneBox.width + 1);
    }
    await expect(pane.locator(".report-review-findings li")).toHaveCount(5);
    const action = page.getByRole("button", { name: "Choose another file" });
    await expect(action).toBeInViewport({ ratio: 1 });
    await expect(page.locator("aside[data-pane='report-review'] [title='Security reports']")).toHaveText("Security reports");
    expect(await page.locator("aside[data-pane='report-review'] [title='Security reports']").evaluate((title) => title.scrollWidth <= title.clientWidth)).toBe(true);
    await shot(page, "report-review-mixed-narrow");
    await pane.locator(".report-review-local").scrollIntoViewIfNeeded();
    await expect(pane.getByText("Matching uses all baseline confidence levels.")).toBeInViewport();
    await shot(page, "report-review-mixed-narrow-scope");
  });
});

/** Whether two boxes overlap. */
const overlaps = (a: { x: number; y: number; width: number; height: number }, b: { x: number; y: number; width: number; height: number }) =>
  a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;

test("Crew report review: a new result right after a cancel removes only the review's own toast, and no toast covers the pane", async () => {
  await withCrew(async (page, gateway, app) => {
    const folder = join(tmpdir(), `report-review-quick-${process.pid}-${Date.now()}`);
    await mkdir(folder, { recursive: true });
    const sarif = JSON.parse(await readFile(resolve("../examples/cyber-pr/sarif-input.json"), "utf8"));
    const quiet = join(folder, "quiet.json");
    await writeFile(quiet, JSON.stringify({ ...sarif, changes: [{ path: "atlas/key.txt", start: 1, end: 2 }] }));
    const broken = join(folder, "broken.json");
    await writeFile(broken, "not json");
    const toasts = page.locator(".ui-toast");

    // An unrelated notice from elsewhere in the app.
    gateway.script([{ text: "Here is a reply." }]);
    await say(page, "Say something.");
    await expect(page.getByText("Here is a reply.")).toBeVisible({ timeout: 30_000 });
    await idle(page);

    // Cancel, then at once pick a file: the cancel notice goes, the unrelated one stays.
    for (const [file, kind, headline] of [[quiet, "none", "No confirmed new findings in this scope"], [broken, "invalid", "Not reviewed"]] as const) {
      // A fresh unrelated notice each round, so its own six seconds never decide the check.
      const copied = toasts.filter({ hasText: "Copied as Markdown" });
      const before = await copied.count();
      await page.getByRole("button", { name: "Nova menu" }).click();
      await page.getByRole("menuitem", { name: "Copy as Markdown" }).click();
      await expect(copied).toHaveCount(before + 1);
      await nextPick(app, null);
      await reviewFrom(page);
      await expect(toasts.filter({ hasText: /^No file chosen/ })).toHaveCount(1);
      await nextPick(app, file);
      await reviewFrom(page);
      const pane = page.locator(".report-review");
      await expect(pane).toHaveAttribute("data-kind", kind);
      await expect(toasts.filter({ hasText: /^No file chosen/ })).toHaveCount(0);
      await expect(toasts.filter({ hasText: "Copied as Markdown" }).last()).toBeVisible();
      await settled(page);
      const heading = pane.getByRole("heading", { level: 2 });
      const name = pane.locator(".report-review-file");
      await expect(heading).toHaveText(headline);
      await expect(name).toHaveText(file.split("/").at(-1)!);
      for (const target of [heading, name, page.locator("aside[data-pane='report-review'] header")]) {
        await expect(target).toBeInViewport({ ratio: 1 });
        const box = (await target.boundingBox())!;
        for (const toast of await toasts.all()) expect(overlaps(box, (await toast.boundingBox())!)).toBe(false);
      }
      await shot(page, `report-review-quick-${kind}`);
    }
  });
});

