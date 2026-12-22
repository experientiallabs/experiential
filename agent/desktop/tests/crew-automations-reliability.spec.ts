import { expect, test } from "@playwright/test";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { auto, banners, botId, feed, setFocused, snapshot, withAutoApp } from "./crew-auto-helpers.js";

test.setTimeout(180_000);

test("Crew automations: a routine run says it finished once, as one banner and one Inbox row naming the routine (B10)", async () => {
  await withAutoApp(async ({ app, page, gateway, errors }) => {
    const nova = await botId(page, "Nova");
    // Wren is open, so Nova's chat is not the one on screen; the window is in the background.
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Wren", exact: true }).click();
    await auto(page, "save", null, { name: "Stretch", instructions: "Remind me to stretch.", chat: { kind: "bot", id: nova }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" });
    await openWorkspaceEntry(page, "Automations");
    const region = page.getByRole("region", { name: "Automations" });
    await region.getByRole("button", { name: /^Stretch, / }).click();
    await setFocused(app, false);
    gateway.script([{ text: "Time to stretch." }]);
    await region.getByRole("complementary", { name: "Stretch" }).getByRole("button", { name: "Run now" }).click();
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    // Give a second notice (the generic run end) time to arrive, so its absence is real.
    await page.waitForTimeout(1500);
    const shown = (await banners(app)).filter((banner) => /Stretch|Nova/.test(`${banner.title} ${banner.body}`));
    expect(shown).toEqual([{ title: "Stretch finished", body: "Time to stretch." }]);
    const entries = (await feed(page)).filter((entry) => entry.chat?.id === nova);
    expect(entries.map((entry) => entry.title)).toEqual(["Stretch finished"]);
    await setFocused(app, true);
    await page.keyboard.press("Escape");
    await page.keyboard.press("ControlOrMeta+Shift+I");
    const notices = page.getByRole("complementary", { name: "Inbox" }).getByRole("region", { name: "Notifications" });
    await expect(notices.getByRole("button", { name: /Stretch finished/ })).toHaveCount(1);
    expect(errors).toEqual([]);
  });
});

test("Crew automations: a run that never sends an event is stopped as lost and retried (B11)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const nova = await botId(page, "Nova");
    const routine = await auto<{ id: string }>(page, "save", null, { name: "Quiet job", instructions: "Do it.", chat: { kind: "bot", id: nova }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" });
    await openWorkspaceEntry(page, "Automations");
    const region = page.getByRole("region", { name: "Automations" });
    await region.getByRole("button", { name: /^Quiet job, / }).click();
    const panel = region.getByRole("complementary", { name: "Quiet job" });
    gateway.script([{ text: "Too late.", delayMs: 60_000 }]);
    await panel.getByRole("button", { name: "Run now" }).click();
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 20_000 }).toBe("running");
    await auto(page, "testAdvanceClock", 16 * 60_000);
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("failed");
    const lost = (await snapshot(page)).runs.at(-1)!;
    expect(lost.detail).toMatch(/^No progress for 15 minutes; stopped\. Retrying at /);
    expect((await snapshot(page)).automations.find((entry) => entry.id === routine.id)!.retryAt).toBeTruthy();
    await expect(panel.getByRole("region", { name: "Recent runs" })).toContainText("No progress for 15 minutes");
  });
});

test("Crew automations: a run refused for credits needs the person (Add credits), is not retried and says so once (B12)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const orin = await botId(page, "Orin");
    const routine = await auto<{ id: string }>(page, "save", null, { name: "Paid job", instructions: "Do it.", chat: { kind: "bot", id: orin }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" });
    await openWorkspaceEntry(page, "Automations");
    const region = page.getByRole("region", { name: "Automations" });
    gateway.script([{ status: 402, error: "Insufficient credits: your balance is empty." }]);
    await region.getByRole("button", { name: /^Paid job, / }).click();
    await region.getByRole("complementary", { name: "Paid job" }).getByRole("button", { name: "Run now" }).click();
    await expect.poll(async () => (await snapshot(page)).automations.find((entry) => entry.id === routine.id)?.needs?.reason, { timeout: 30_000 }).toBe("credits");
    const entry = (await snapshot(page)).automations.find((item) => item.id === routine.id)!;
    expect(entry.retryAt).toBeUndefined();
    await expect(region.getByRole("button", { name: "Add credits" }).first()).toBeVisible();
    const notices = (await feed(page)).filter((item) => item.chat?.id === orin);
    expect(notices.filter((item) => item.kind === "needs-you").map((item) => item.title)).toEqual(["Paid job needs you"]);
    expect(notices.filter((item) => item.kind === "failed")).toEqual([]);
  });
});
