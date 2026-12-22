import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { box, composerAction, idle, launchCrew, say, userTexts, withCrew } from "./crew-chat-helpers.js";

const queue = (page: Page) => page.getByRole("region", { name: "Queued messages" });
const stop = (page: Page) => page.getByRole("button", { name: "Stop", exact: true }).first();
/** How many completion requests reaching the gateway carry `text` in a user message. */
const carrying = (gateway: FakeGateway, text: string) => gateway.completions().filter((body) => userTexts(body).join(" ").includes(text)).length;

/** Starts a slow reply, queues `text` (shown in the queue as `shown`) with Tab, runs `before`, and deletes it from the queue (the Undo toast shows). */
async function queueAndDelete(page: Page, text: string, shown = text, before?: () => Promise<void>): Promise<void> {
  await say(page, "Do something slow");
  await expect(stop(page)).toBeVisible({ timeout: 15_000 });
  await box(page).fill(text);
  await box(page).press("Tab");
  await expect(queue(page)).toContainText(shown);
  await before?.();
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

/** A model that reasons, so a message's own effort reaches the request. */
const REASONING = [{ id: "experiential-large", object: "model", created: 0, owned_by: "exp", supports_reasoning: true, supported_reasoning_efforts: ["low", "high"] }];
async function withReasoning(run: (page: Page, gateway: FakeGateway, app: ElectronApplication) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-undo-"));
  const gateway = await startFakeGateway([], REASONING);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const errors: string[] = []; launched.page.on("pageerror", (error) => errors.push(error.message));
    await run(launched.page, gateway, app);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
}

test("Crew chat: Undo restores a deleted queued message whole, with its own effort and skill", async () => {
  test.setTimeout(120_000);
  await withReasoning(async (page, gateway) => {
    await page.evaluate(() => window.desktop.crew.invoke("skills", "create", "library", { name: "sum-up", description: "Sum something up.", instructions: "Summarize {input} in one line." }));
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Orin", exact: true }).click();
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    // This chat asks Low; the bot itself stays on Auto.
    await composerAction(page, "Reasoning effort", /^Low/);
    await expect(page.getByText("Effort: Low")).toBeVisible();
    gateway.script([{ text: "Slow work.", delayMs: 6000 }, { text: "Restored answer." }]);
    // The chat's effort goes back to the bot's before Undo: the restored message keeps its own Low.
    await queueAndDelete(page, "/sum-up the release notes", "the release notes", async () => {
      await page.getByRole("button", { name: "Use the bot's effort" }).click();
      await expect(page.getByText("Effort: Low")).toHaveCount(0);
    });
    await expect(page.getByText("Slow work.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await page.getByRole("button", { name: "Undo" }).click();
    await expect(page.getByText("Restored answer.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    expect(carrying(gateway, "the release notes")).toBe(1);
    const sent = gateway.completions().at(-1)!;
    expect(sent).toMatchObject({ model: "experiential-large", reasoning_effort: "low" });
    expect(JSON.stringify(sent.messages)).toContain("Summarize the release notes in one line.");
  });
});
