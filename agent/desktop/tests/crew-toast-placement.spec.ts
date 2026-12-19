import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { en } from "../src/renderer/crew/locales/en.js";
import { fa } from "../src/renderer/crew/locales/fa.js";
import { idle, say, withCrew } from "./crew-chat-helpers.js";

const shotDir = process.env.CREW_SHOTS;
type Box = { x: number; y: number; width: number; height: number };
const overlaps = (a: Box, b: Box) => a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
const settled = (page: Page) => page.evaluate(async () => { await Promise.all(document.getAnimations().map((animation) => animation.finished.catch(() => {}))); });

/** An unrelated notice from elsewhere in the app: the chat menu's Copy as Markdown, in the window's language. */
async function unrelatedToast(page: Page, words: typeof en) {
  await page.getByRole("button", { name: words["chatui.heading.menu"].replace("{name}", "Nova") }).click();
  await page.getByRole("menuitem", { name: words["chatui.heading.copyMarkdown"] }).click();
  await expect(page.locator(".ui-toast").filter({ hasText: words["chatui.heading.copiedMarkdown"] }).last()).toBeVisible();
  await settled(page);
}

/** The toast stack has room to read, stays in the window, and covers no part of the open pane. */
async function expectClearOfPane(page: Page, words: typeof en, step: string) {
  await unrelatedToast(page, words);
  const pane = (await page.locator("aside[data-pane='report-review']").boundingBox())!;
  const column = (await page.locator(".crew-chat-column").boundingBox())!;
  const viewport = await page.evaluate(() => window.innerWidth);
  for (const toast of await page.locator(".ui-toast").all()) {
    const box = (await toast.boundingBox())!;
    expect(box.width, step).toBeGreaterThanOrEqual(200);
    expect(box.x, step).toBeGreaterThanOrEqual(0);
    expect(box.x + box.width, step).toBeLessThanOrEqual(viewport);
    expect(overlaps(box, pane), step).toBe(false);
    // Centered on the chat column, whichever side of the pane it is on.
    expect(Math.abs(box.x + box.width / 2 - (column.x + column.width / 2)), step).toBeLessThanOrEqual(2);
  }
}

/** With no pane, the stack is back in its own place: bottom-start, 16px from the window's start edge, 340px wide at most. */
async function expectDefaultPlacement(page: Page, words: typeof en) {
  await unrelatedToast(page, words);
  const viewport = await page.evaluate(() => window.innerWidth);
  const rtl = await page.evaluate(() => document.documentElement.dir === "rtl");
  const box = (await page.locator(".ui-toast").last().boundingBox())!;
  expect(Math.round(rtl ? viewport - (box.x + box.width) : box.x)).toBe(16);
  expect(box.width).toBeLessThanOrEqual(Math.min(340, viewport - 32));
  expect(await page.evaluate(() => document.documentElement.style.getPropertyValue("--crew-toast-center"))).toBe("");
}

async function openReview(page: Page, app: ElectronApplication, file: string, words: typeof en) {
  await app.evaluate(({ dialog }, picked) => {
    dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [picked] })) as typeof dialog.showOpenDialog;
  }, file);
  await page.getByRole("button", { name: words["chatui.composer.add"], exact: true }).click();
  await page.getByRole("menuitem", { name: words["reportReview.menu"] }).click();
  await expect(page.locator(".report-review")).toHaveAttribute("data-kind", "none");
}

test("Crew toasts: beside a side pane in either direction, with the sidebars shown, hidden or resized, and back in place when it closes", async () => {
  await withCrew(async (page, gateway, app) => {
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1280, 800));
    const folder = join(tmpdir(), `toast-placement-${process.pid}-${Date.now()}`);
    await mkdir(folder, { recursive: true });
    const sarif = JSON.parse(await readFile(resolve("../examples/cyber-pr/sarif-input.json"), "utf8"));
    const quiet = join(folder, "quiet.json");
    await writeFile(quiet, JSON.stringify({ ...sarif, changes: [{ path: "atlas/key.txt", start: 1, end: 2 }] }));
    gateway.script([{ text: "Here is a reply." }]);
    await say(page, "Say something.");
    await expect(page.getByText("Here is a reply.")).toBeVisible({ timeout: 30_000 });
    await idle(page);

    for (const [words, dir] of [[en, "ltr"], [fa as unknown as typeof en, "rtl"]] as const) {
      if (dir === "rtl") {
        await page.evaluate(() => window.desktop.crew.invoke("shell", "change", { language: "fa" }));
        await expect.poll(() => page.evaluate(() => document.documentElement.dir)).toBe("rtl");
      }
      await openReview(page, app, quiet, words);
      // The pane sits after the chat in reading order: right of it in a left-to-right window, left of it in Persian.
      const [paneX, columnX] = await Promise.all([page.locator("aside[data-pane='report-review']").boundingBox(), page.locator(".crew-chat-column").boundingBox()]).then(([pane, column]) => [pane!.x, column!.x]);
      expect(dir === "rtl" ? paneX! < columnX! : paneX! > columnX!).toBe(true);
      await expectClearOfPane(page, words, `${dir} with both sidebars`);
      if (shotDir) { await mkdir(shotDir, { recursive: true }); await page.screenshot({ path: `${shotDir}/toast-beside-pane-${dir}.png` }); }
      // The workspace (right sidebar) hidden, shown again, then resized from the keyboard: the pane moves without resizing.
      await page.getByRole("button", { name: "Hide workspace" }).click();
      await expectClearOfPane(page, words, `${dir} without the workspace`);
      await page.getByRole("button", { name: "Show workspace" }).click();
      const divider = page.getByRole("separator", { name: "Workspace" });
      await divider.focus();
      for (let i = 0; i < 6; i++) await divider.press("ArrowLeft");
      await expectClearOfPane(page, words, `${dir} with a resized workspace`);
      // The conversations sidebar hidden: in a right-to-left window the pane can then touch the window's edge.
      await page.getByRole("button", { name: "Hide conversations" }).click();
      await expectClearOfPane(page, words, `${dir} without the conversations sidebar`);
      if (shotDir && dir === "rtl") await page.screenshot({ path: `${shotDir}/toast-beside-pane-rtl-no-sidebar.png` });
      await page.getByRole("button", { name: "Show conversations" }).click();
      await expectClearOfPane(page, words, `${dir} with the conversations sidebar back`);
      // Closing the pane puts the stack back in its own place.
      await page.locator("aside[data-pane='report-review'] header").getByRole("button").last().click();
      await expect(page.locator(".report-review")).toHaveCount(0);
      await expectDefaultPlacement(page, words);
    }
  });
});
