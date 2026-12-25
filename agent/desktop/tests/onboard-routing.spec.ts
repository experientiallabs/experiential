import { expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { launchCrew, MODELS, starterCrew } from "./crew-helpers.js";
import { openChannelSettings } from "./crew-profile-tabs.js";

/** Pick automatically: a cold connection gets longer to answer; a routing timeout marks the lead's reply in its header only. */
const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
async function say(page: Page, text: string) { const box = page.getByRole("textbox", { name: "Message" }); await box.fill(text); await box.press("Enter"); }
const idle = (page: Page) => expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0, { timeout: 30_000 });

test("Pick automatically: a slow first routing answer still picks (cold allowance); a slow warm one lets the lead answer with a quiet mark", async () => {
  test.setTimeout(120_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-routing-budget-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let page: Page;
    ({ app, page } = await launchCrew(root, gateway, (next) => expect(next.getByRole("heading", { name: "Build your crew" })).toBeVisible()));
    await starterCrew(page);
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    await openChannelSettings(page, "Room");
    const room = page.locator("aside.crew-settings").getByRole("region", { name: "Room", exact: true });
    await room.getByRole("button", { name: /^Who responds: / }).click();
    await page.getByRole("menu", { name: "Who responds" }).getByRole("menuitemcheckbox", { name: /^Pick automatically/ }).click();
    await expect.poll(() => page.evaluate(async () => (await window.desktop.crew.roster()).channels[0]!.responder)).toBe("auto");
    await page.keyboard.press("Escape");

    // The first routing call of the session is cold: 2.5 s is inside its 4 s allowance, so Orin is picked.
    gateway.script([{ text: '{"choice":"orin","probability":0.9}', delayMs: 2_500 }, { text: "Orin answers." }]);
    await say(page, "who knows the research?");
    await expect(page.getByText("Orin answers.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const orinReply = page.locator(".crew-msg-bot", { hasText: "Orin answers." });
    await expect(orinReply.locator("[data-mark=routing-timeout]")).toHaveCount(0);

    // Warm now: the same 2.5 s is past its 1.5 s, so the lead answers, and only its header says why.
    gateway.script([{ text: '{"choice":"orin","probability":0.9}', delayMs: 2_500 }, { text: "Lead answers." }]);
    await say(page, "and the launch date?");
    await expect(page.getByText("Lead answers.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const leadReply = page.locator(".crew-msg-bot", { hasText: "Lead answers." });
    const mark = leadReply.locator(".crew-msg-head").getByRole("img", { name: "Picked automatically timed out, so the lead answered" });
    await expect(mark).toBeVisible();
    await expect(mark).toHaveAttribute("title", "Picked automatically timed out, so the lead answered");
    // No extra line in the chat says it.
    await expect(page.getByText("Picked automatically timed out")).toHaveCount(0);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
