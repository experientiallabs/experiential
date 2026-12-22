import { expect, test, type Page } from "@playwright/test";
import type { FakeGateway } from "../../src/testing/fake-gateway.js";
import { box, idle, say, userTexts, withCrew } from "./crew-chat-helpers.js";

const queue = (page: Page) => page.getByRole("region", { name: "Queued messages" });
const stop = (page: Page) => page.getByRole("button", { name: "Stop", exact: true }).first();
/** How many completion requests reaching the gateway carry `text` in a user message. */
const carrying = (gateway: FakeGateway, text: string) => gateway.completions().filter((body) => userTexts(body).join(" ").includes(text)).length;

/** Starts a slow reply, queues `text` behind it with Tab, and deletes it from the queue (the Undo toast shows). */
async function queueAndDelete(page: Page, text: string): Promise<void> {
  await say(page, "Do something slow");
  await expect(stop(page)).toBeVisible({ timeout: 15_000 });
  await box(page).fill(text);
  await box(page).press("Tab");
  await expect(queue(page)).toContainText(text);
  await queue(page).getByRole("button", { name: "Delete queued message" }).click();
  await expect(queue(page)).toHaveCount(0);
  // Hovering the toast holds it, so the Undo can wait for the reply to end.
  await page.getByRole("button", { name: "Undo" }).hover();
}

test("Crew chat: a queued message restored with Undo after the reply ended is sent at once", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway) => {
    gateway.script([{ text: "Slow work.", delayMs: 3000 }, { text: "Restored answer." }]);
    await queueAndDelete(page, "After the slow one");
    // The reply finishes while the message is out of the queue: the bot is idle when Undo lands.
    await expect(page.getByText("Slow work.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(carrying(gateway, "After the slow one")).toBe(0);
    await page.getByRole("button", { name: "Undo" }).click();
    // The restored message behaves like a new one: the idle bot answers it now.
    await expect(page.getByText("Restored answer.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(carrying(gateway, "After the slow one")).toBe(1);
    await expect(queue(page)).toHaveCount(0);
    await expect(page.getByTestId("turn").last().locator(".crew-msg-user .crew-bubble")).toHaveText(["After the slow one"]);
  });
});

test("Crew chat: a queued message restored with Undo while the bot works waits, then is sent once", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway) => {
    gateway.script([{ text: "Slow work.", delayMs: 5000 }, { text: "Restored answer." }]);
    await queueAndDelete(page, "After the slow one");
    await expect(stop(page)).toBeVisible();
    await page.getByRole("button", { name: "Undo" }).click();
    // Still working: it waits in the queue and has not reached the model.
    await expect(queue(page)).toContainText("After the slow one");
    expect(carrying(gateway, "After the slow one")).toBe(0);
    await expect(page.getByText("Restored answer.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(carrying(gateway, "After the slow one")).toBe(1);
    await expect(queue(page)).toHaveCount(0);
  });
});
