import { expect, test, type Page } from "@playwright/test";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { auto, botId, invoke, snapshot, withAutoApp } from "./crew-auto-helpers.js";

test.setTimeout(180_000);

const routine = (name: string, bot: string, extra: Record<string, unknown> = {}) =>
  ({ name, instructions: "Do it.", chat: { kind: "bot", id: bot }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC", ...extra });
const region = (page: Page) => page.getByRole("region", { name: "Automations" });

test("Crew automations page: the Department chip filters the list, and the empty page's example opens New with it (GP-19)", async () => {
  await withAutoApp(async ({ page }) => {
    await openWorkspaceEntry(page, "Automations");
    await region(page).getByRole("button", { name: "Try: every morning, summarize my inbox" }).click();
    const dialog = page.getByRole("dialog", { name: "What should happen?" });
    await expect(dialog.getByRole("textbox")).toHaveValue("every morning, summarize my inbox");
    await page.keyboard.press("Escape");
    await page.keyboard.press("Escape");

    const nova = await botId(page, "Nova"), orin = await botId(page, "Orin");
    await invoke(page, "departments", "create", "Build", [nova]);
    await invoke(page, "departments", "create", "Research", [orin]);
    await auto(page, "save", null, routine("Ship notes", nova));
    await auto(page, "save", null, routine("Paper digest", orin));
    await openWorkspaceEntry(page, "Automations");
    await expect(region(page).getByRole("button", { name: /^Ship notes, / })).toBeVisible();
    await region(page).getByRole("button", { name: /^Department: / }).click();
    await page.getByRole("menu").last().getByRole("menuitemcheckbox", { name: "Research", exact: true }).click();
    await expect(region(page).getByRole("button", { name: /^Paper digest, / })).toBeVisible();
    await expect(region(page).getByRole("button", { name: /^Ship notes, / })).toHaveCount(0);
  });
});

test("Crew automations page: a run out of time needs the person, with its reason and Run now as the fix (GP-19)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const nova = await botId(page, "Nova");
    const entry = await auto<{ id: string }>(page, "save", null, routine("Long report", nova, { timeoutMinutes: 5 }));
    await openWorkspaceEntry(page, "Automations");
    gateway.script([{ text: "Still going.", delayMs: 8_000 }, { text: "Done this time." }]);
    await region(page).getByRole("button", { name: /^Long report, / }).click();
    await region(page).getByRole("complementary", { name: "Long report" }).getByRole("button", { name: "Run now" }).click();
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 20_000 }).toBe("running");
    await auto(page, "testAdvanceClock", 6 * 60_000);
    await expect.poll(async () => (await snapshot(page)).automations.find((item) => item.id === entry.id)?.needs?.reason, { timeout: 30_000 }).toBe("timed-out");
    await region(page).getByRole("button", { name: "Close details" }).click();
    const row = region(page).getByRole("listitem").filter({ hasText: "Long report" });
    await expect(row).toContainText("Needs you: It ran out of time");
    await expect(row.locator("svg.lucide-triangle-alert")).toHaveCount(1);
    await row.getByRole("button", { name: "Run now" }).click();
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    await expect(row).not.toContainText("Needs you");
  });
});

test("Crew automations page: a webhook takes ten calls a minute, and a two-field filter skips a body matching one (GP-19)", async () => {
  await withAutoApp(async ({ page }) => {
    const nova = await botId(page, "Nova");
    await openWorkspaceEntry(page, "Automations");
    await region(page).getByRole("button", { name: "New", exact: true }).click();
    await page.getByRole("dialog", { name: "What should happen?" }).getByRole("button", { name: "Set it up yourself" }).click();
    const editor = page.getByRole("dialog", { name: "New automation" });
    await editor.getByRole("radio", { name: "Webhook" }).click();
    await editor.getByLabel("Name", { exact: true }).fill("Deploys");
    await editor.getByLabel("Field 1 path").fill("action");
    await editor.getByLabel("Field 1 value").fill("opened");
    await editor.getByRole("button", { name: "Add a field" }).click();
    await editor.getByLabel("Field 2 path").fill("repo.name");
    await editor.getByLabel("Field 2 value").fill("app");
    await editor.getByLabel("What it does").fill("Summarize.");
    await editor.getByRole("button", { name: "Create" }).click();
    const panel = region(page).getByRole("complementary", { name: "Deploys" });
    await expect(panel).toContainText('Only when action is "opened". Only when repo.name is "app".');
    const hook = (await snapshot(page)).automations.find((item) => item.name === "Deploys")!;
    const url = `${(await snapshot(page)).webhookBase}/hooks/${hook.webhook!.token}`;
    const secret = await auto<string>(page, "secret", hook.id);
    const post = (body: unknown) => fetch(url, { method: "POST", headers: { authorization: `Bearer ${secret}`, "content-type": "application/json" }, body: JSON.stringify(body) });
    expect((await post({ action: "opened", repo: { name: "other" } })).status).toBe(202);
    expect((await snapshot(page)).runs).toEqual([]);
    for (let call = 0; call < 9; call++) await post({ action: "closed" });
    expect((await post({ action: "closed" })).status).toBe(429);
    const calls = panel.getByRole("region", { name: "Recent calls" });
    await expect(calls.getByText("Turned away: too many still waiting").first()).toBeVisible();
    await expect(calls.getByText("Skipped: it didn't match the filter").first()).toBeVisible();
    await expect(panel.getByText("Send the secret as a Bearer token, or sign the body with it (X-Hub-Signature-256).")).toBeVisible();
  });
});
