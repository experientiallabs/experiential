import { expect, test } from "@playwright/test";
import { idle, say, userTexts, withCrew } from "./crew-chat-helpers.js";

const swarmCall = (task: string, items: string[]) => ({ calls: [{ name: "swarm", arguments: { task, instructions: "Report uptime.", items } }] });

test("Crew swarm card: the plan waits for Run, Edit drops a part and sets how many run at once, then done of total with a row per part that opens its thread", async () => {
  test.setTimeout(150_000);
  await withCrew(async (page, gateway) => {
    gateway.script([swarmCall("Check three sites", ["a.example", "b.example", "c.example"]),
      { text: "Part done.", delayMs: 300 }, { text: "Part done.", delayMs: 300 }, { text: "Two sites are up." }]);
    await say(page, "Swarm over the three sites");
    const card = page.getByLabel("Swarm: Check three sites");
    await expect(card.getByRole("button", { name: "Run", exact: true })).toBeVisible({ timeout: 30_000 });
    await expect(card).toContainText("Tasks: 3, 3 at once");
    await expect(card).toContainText("experiential-large");

    // Edit: one part per line; drop b.example, and run one at a time.
    await card.getByRole("button", { name: "Edit" }).click();
    await card.getByRole("textbox", { name: "One task per line" }).fill("a.example\nc.example");
    await card.getByRole("button", { name: /^At once/ }).click();
    await page.getByRole("menuitemcheckbox", { name: "1 at once" }).or(page.getByRole("menuitem", { name: "1 at once" })).first().click();
    await expect(card).toContainText("Tasks: 2, 1 at once");
    await card.getByRole("button", { name: "Run", exact: true }).click();

    await expect(page.getByText("Two sites are up.")).toBeVisible({ timeout: 60_000 });
    await idle(page);
    await expect(card.getByRole("status")).toHaveText("2 of 2 done");
    await expect(card.getByRole("listitem")).toHaveCount(2);
    await card.getByRole("button", { name: "c.example" }).click();
    await expect(page.locator("main > header")).toContainText("/");
    await expect(page.getByText("Part done.")).toBeVisible();
  });
});

test("Crew swarm card: /swarm asks for a swarm, the saved at-once count comes back, and Cancel runs nothing", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway) => {
    gateway.script([swarmCall("Check two sites", ["a.example", "b.example"]), { text: "Part done." }, { text: "Part done." }, { text: "Both up." }]);
    await say(page, "Check both");
    const first = page.getByLabel("Swarm: Check two sites");
    await first.getByRole("button", { name: /^At once/ }).click({ timeout: 30_000 });
    await page.getByRole("menuitemcheckbox", { name: "1 at once" }).or(page.getByRole("menuitem", { name: "1 at once" })).first().click();
    await first.getByRole("button", { name: "Run", exact: true }).click();
    await expect(page.getByText("Both up.")).toBeVisible({ timeout: 60_000 });
    await idle(page);

    gateway.script([swarmCall("Check the docs", ["intro", "guide"]), { text: "Fine, not running it." }]);
    await say(page, "/swarm Check the intro and the guide");
    const card = page.getByLabel("Swarm: Check the docs");
    await expect(card.getByRole("button", { name: "Run", exact: true })).toBeVisible({ timeout: 30_000 });
    expect(userTexts(gateway.completions().at(-1)!).join(" ")).toContain("swarm tool");
    await expect(card).toContainText("Tasks: 2, 1 at once");
    const before = gateway.completions().length;
    await card.getByRole("button", { name: "Cancel" }).click();
    await expect(page.getByText("Fine, not running it.")).toBeVisible({ timeout: 30_000 });
    await expect(card.getByRole("status")).toHaveText("Cancelled before it ran");
    expect(gateway.completions().length).toBe(before + 1);
  });
});
