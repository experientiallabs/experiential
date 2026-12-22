import { expect, test } from "@playwright/test";
import { idle, say, withCrew } from "./crew-chat-helpers.js";

test("Crew swarm card: a swarm call shows its task and parts, counts them done, and each part opens its thread", async () => {
  test.setTimeout(150_000);
  await withCrew(async (page, gateway) => {
    gateway.script([
      { calls: [{ name: "swarm", arguments: { task: "Check three sites", instructions: "Report uptime.", items: ["a.example", "b.example", "c.example"] } }] },
      { text: "Part done.", delayMs: 400 }, { text: "Part done.", delayMs: 400 }, { text: "Part done.", delayMs: 400 },
      { text: "All three sites are up." },
    ]);
    await say(page, "Swarm over the three sites");
    const card = page.getByLabel("Swarm: Check three sites");
    // Before it runs, the card shows the parts as Starting and the approval asks once.
    await expect(card.getByRole("listitem")).toHaveCount(3, { timeout: 30_000 });
    await page.getByRole("region", { name: "Tool approval" }).getByRole("button", { name: "Allow once" }).click({ timeout: 30_000 });
    await expect(card).toBeVisible({ timeout: 30_000 });
    await expect(card).toContainText("Tasks: 3");
    await expect(card).toContainText("experiential-large");
    await expect(page.getByText("All three sites are up.")).toBeVisible({ timeout: 60_000 });
    await idle(page);
    await expect(card.getByRole("status")).toHaveText("3 of 3 done");
    await expect(card.getByRole("listitem")).toHaveCount(3);
    await card.getByRole("button", { name: "b.example" }).click();
    await expect(page.locator("main > header")).toContainText("/");
    await expect(page.getByText("Part done.")).toBeVisible();
  });
});
