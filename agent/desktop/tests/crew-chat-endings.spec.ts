import { expect, test } from "@playwright/test";
import { mkdir, writeFile } from "node:fs/promises";
import { box, idle, say, withCrew } from "./crew-chat-helpers.js";

/** One white pixel. */
const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=", "base64");

test("Crew message rows: the reply pops as the working line turns into it, and an attached picture shows as a thumbnail above the text", async ({}, testInfo) => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway, app) => {
    gateway.script([{ text: "Here it is.", delayMs: 800 }]);
    const popped = page.waitForSelector("[data-message$=':bot'][data-pop]", { state: "attached", timeout: 30_000 });
    await say(page, "Show me");
    await popped;
    await expect(page.locator("[data-message$=':bot'][data-pop]")).toHaveCount(0, { timeout: 5_000 });
    await idle(page);

    const file = testInfo.outputPath("photo.png");
    await mkdir(testInfo.outputDir, { recursive: true });
    await writeFile(file, PNG);
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [path] })) as typeof dialog.showOpenDialog; }, file);
    await page.getByRole("button", { name: "Add", exact: true }).click();
    await page.getByRole("menuitem", { name: "Attach files" }).click();
    gateway.script([{ text: "Nice photo." }]);
    await say(page, "What is this?");
    await expect(page.getByText("Nice photo.")).toBeVisible({ timeout: 30_000 });
    const mine = page.locator("[data-message$=':user']").last();
    const thumb = mine.getByRole("button", { name: /^Open .*\.png$/ });
    await expect(thumb.locator("img")).toBeVisible();
    // The picture sits above the message text.
    const [picture, words] = await Promise.all([thumb.boundingBox(), mine.locator(".crew-bubble").boundingBox()]);
    expect(picture!.y + picture!.height).toBeLessThanOrEqual(words!.y + 1);
  });
});

test("Crew endings: a message that cannot start a new conversation says so with Retry", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page) => {
    await page.keyboard.press("ControlOrMeta+Shift+N");
    await expect(page.locator("main > header")).toContainText("New conversation");
    // Setup: the new thread is archived behind the open chat, so its first message cannot start.
    await page.evaluate(async () => {
      const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
      const thread = nova.threads.find((id) => id !== nova.conversationId)!;
      await window.desktop.crew.archiveThread({ kind: "bot", id: nova.id, thread }, true);
    });
    await box(page).fill("Hello there");
    await box(page).press("Enter");
    const failed = page.getByRole("alert").filter({ hasText: "Couldn't start this conversation" });
    await expect(failed).toBeVisible({ timeout: 15_000 });
    await expect(failed.getByRole("button", { name: "Retry" })).toBeVisible();
  });
});

test("Crew endings: a turn the app stops for making no progress says it stalled, not that you stopped it", async () => {
  test.setTimeout(300_000);
  await withCrew(async (page, gateway) => {
    await page.evaluate(() => window.desktop.crew.saveSettings({ stallMinutes: 1 } as unknown as Parameters<typeof window.desktop.crew.saveSettings>[0]));
    gateway.script([{ text: "Never arrives.", delayMs: 280_000 }]);
    await say(page, "Do something slow");
    const ending = page.getByText("No progress for 1 min, so the app stopped this turn.");
    await expect(ending).toBeVisible({ timeout: 200_000 });
    await expect(page.getByText("You stopped this.")).toHaveCount(0);
  });
});
