import { expect, test } from "@playwright/test";
import { idle, say, withCrew } from "./crew-chat-helpers.js";

test("Crew swarm card: a swarm call shows its task and parts, counts them done, and each part opens its thread", async () => {
  test.setTimeout(150_000);
  await withCrew(async (page, gateway) => {
    // Setup: Nova runs its tools without cards, so the swarm starts at once.
    await page.evaluate(async () => {
      const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
      await window.desktop.crew.patchBot(nova.id, { settings: { approval: { level: "full", allowlist: [] } } });
    });
    gateway.script([
      { calls: [{ name: "swarm", arguments: { task: "Check three sites", instructions: "Report uptime.", items: ["a.example", "b.example", "c.example"] } }] },
      { text: "Part done.", delayMs: 400 }, { text: "Part done.", delayMs: 400 }, { text: "Part done.", delayMs: 400 },
      { text: "All three sites are up." },
    ]);
    await say(page, "Swarm over the three sites");
    const card = page.getByLabel("Swarm: Check three sites");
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
