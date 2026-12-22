import { expect, test, type Page } from "@playwright/test";
import { idle, say, withCrew } from "./crew-chat-helpers.js";

const pill = (page: Page) => page.getByRole("button", { name: "Nova menu", exact: true });
const menu = (page: Page) => page.getByRole("menu", { name: "Nova menu" });
const bash = (command: string) => ({ calls: [{ name: "bash", arguments: { command } }] });

test("Crew chat menu: the conversation's usage, run history, chat activity toggles, and one digest line for a turn of several steps", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway) => {
    // Three plain reads of its own folder (no card), then the reply: one digest line with View trace.
    gateway.script([bash("ls"), bash("ls -la"), bash("cat SOUL.md"), { text: "Looked around.", cost: 0.25 }]);
    await say(page, "Look around");
    await expect(page.getByText("Looked around.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    gateway.script([{ text: "Second answer.", cost: 0.5 }]);
    await say(page, "Again");
    await expect(page.getByText("Second answer.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const digest = page.locator(".insights-digest");
    await expect(digest).toHaveCount(1);
    await expect(digest).toContainText("What this turn did: 3 steps");
    await digest.getByRole("button", { name: "View trace" }).click();
    const trace = page.getByRole("dialog", { name: "Run of Nova" });
    await expect(trace).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(trace).toHaveCount(0);

    // Usage: the conversation's total, which opens Settings at spending.
    await pill(page).click();
    const usage = menu(page).getByRole("menuitem", { name: /^Usage/ });
    await expect(usage).toContainText("credits");
    await usage.click();
    await expect(page.getByRole("dialog", { name: "Settings", exact: true })).toBeVisible();
    await page.keyboard.press("Escape");

    // Chat activity: Tool activity hides the steps; Routine updates toggles run strips.
    await pill(page).click();
    await menu(page).getByRole("menuitem", { name: "Chat activity" }).click();
    await page.getByRole("menuitemcheckbox", { name: "Tool activity" }).click();
    await expect.poll(() => page.evaluate(() => document.documentElement.hasAttribute("data-crew-hide-steps"))).toBe(true);
    await pill(page).click();
    await menu(page).getByRole("menuitem", { name: "Chat activity" }).click();
    await expect(page.getByRole("menuitemcheckbox", { name: "Tool activity" })).toHaveAttribute("aria-checked", "false");
    await expect(page.getByRole("menuitemcheckbox", { name: "Routine updates" })).toHaveAttribute("aria-checked", "true");
    await page.getByRole("menuitemcheckbox", { name: "Routine updates" }).click();
    await pill(page).click();
    await menu(page).getByRole("menuitem", { name: "Chat activity" }).click();
    await expect(page.getByRole("menuitemcheckbox", { name: "Routine updates" })).toHaveAttribute("aria-checked", "false");
    await page.keyboard.press("Escape"); await page.keyboard.press("Escape");

    // Run history opens Automations on its runs, for this bot.
    await pill(page).click();
    await menu(page).getByRole("menuitem", { name: "Run history" }).click();
    const automations = page.getByRole("region", { name: "Automations" });
    await expect(automations).toBeVisible();
    await expect(automations.getByRole("radio", { name: "Runs" })).toHaveAttribute("aria-checked", "true");
  });
});
