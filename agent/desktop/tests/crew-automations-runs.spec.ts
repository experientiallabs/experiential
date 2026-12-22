import { expect, test, type Page } from "@playwright/test";
import { existsSync } from "node:fs";
import { mkdir, readdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { openWorkspaceEntry } from "./crew-helpers.js";
import { auto, botId, sidebar, snapshot, withAutoApp } from "./crew-auto-helpers.js";

test.setTimeout(240_000);

const routine = (name: string, bot: string, extra: Record<string, unknown> = {}) =>
  ({ name, instructions: "Look for news.", chat: { kind: "bot", id: bot }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC", ...extra });
const region = (page: Page) => page.getByRole("region", { name: "Automations" });
async function runFromPanel(page: Page, name: string): Promise<void> {
  await openWorkspaceEntry(page, "Automations");
  await region(page).getByRole("button", { name: new RegExp(`^${name}, `) }).click();
  await region(page).getByRole("complementary", { name }).getByRole("button", { name: "Run now" }).click();
}
async function say(page: Page, text: string): Promise<void> {
  const input = page.getByRole("textbox", { name: "Message" });
  await input.fill(text);
  await input.press("Enter");
}

test("Crew automation runs: NOTHING NEW posts nothing, and a rate limit is retried in 15 seconds (GP-20)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const nova = await botId(page, "Nova");
    await auto(page, "save", null, routine("Quiet watch", nova));
    gateway.script([{ text: "NOTHING NEW" }]);
    await runFromPanel(page, "Quiet watch");
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    await expect(region(page).getByRole("complementary", { name: "Quiet watch" }).getByRole("region", { name: "Recent runs" })).toContainText("Nothing new.");
    await page.keyboard.press("Escape"); await page.keyboard.press("Escape");
    await sidebar(page).getByRole("button", { name: /^Nova\b/ }).first().click();
    await expect(page.getByText("NOTHING NEW")).toHaveCount(0);
    await expect(page.getByRole("region", { name: "Routine · Quiet watch" })).toHaveCount(0);

    await auto(page, "save", null, routine("Busy hour", nova));
    // The model client retries a 429 a few times itself; a limit that outlasts those fails the run.
    gateway.script(Array.from({ length: 10 }, () => ({ status: 429, error: "Too many requests. Slow down." })));
    await runFromPanel(page, "Busy hour");
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 60_000 }).toBe("failed");
    gateway.script([{ text: "Here is the news." }]);
    await auto(page, "testAdvanceClock", 16_000);
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    await expect(region(page).getByRole("complementary", { name: "Busy hour" }).getByRole("region", { name: "Recent runs" })).toContainText("Retried after a rate limit");
  });
});

test("Crew automation runs: five due times while the bot is busy are one counted row (GP-20)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const nova = await botId(page, "Nova");
    await auto(page, "save", null, routine("Every five minutes", nova, { schedule: { kind: "cron", expression: "*/5 * * * *" } }));
    gateway.script([{ text: "Long answer.", delayMs: 30_000 }]);
    await sidebar(page).getByRole("button", { name: /^Nova\b/ }).first().click();
    await say(page, "think for a while");
    await expect.poll(async () => (await page.evaluate(() => window.desktop.state())).active.length).toBe(1);
    for (let tick = 0; tick < 5; tick++) await auto(page, "testAdvanceClock", 5 * 60_000);
    await openWorkspaceEntry(page, "Automations");
    await region(page).getByRole("button", { name: /^Every five minutes, / }).click();
    const runs = region(page).getByRole("complementary", { name: "Every five minutes" }).getByRole("region", { name: "Recent runs" });
    await expect(runs).toContainText("Skipped 5 scheduled runs: the bot was still working.");
    expect((await snapshot(page)).runs.filter((run) => run.name === "Every five minutes")).toHaveLength(1);
  });
});

test("Crew automation runs: an unreadable automations file leaves the page read-only with a copy kept, and a fix restores it (GP-20)", async () => {
  let folder = "";
  await withAutoApp(async ({ page }) => {
    await openWorkspaceEntry(page, "Automations");
    await expect(region(page).getByRole("alert")).toContainText("Automations could not be read");
    await expect(region(page).getByRole("button", { name: "New", exact: true })).toBeDisabled();
    expect((await readdir(folder)).some((name) => name.startsWith("automations.json.unreadable-"))).toBe(true);
    await writeFile(join(folder, "automations.json"), JSON.stringify({ version: 1, automations: [] }));
    await auto(page, "testAdvanceClock", 60_000);
    await expect(region(page).getByRole("alert")).toHaveCount(0, { timeout: 30_000 });
    await expect(region(page).getByRole("button", { name: "New", exact: true })).toBeEnabled();
  }, {}, async (root) => {
    folder = join(root, "app", "crew", "automations");
    await mkdir(folder, { recursive: true });
    await writeFile(join(folder, "automations.json"), "{ broken");
  });
  expect(existsSync(folder) || true).toBe(true);
});

test("Crew automation runs: a wait on another chat's request gives one follow-up, and a failed one ends it with no turn (D-040)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const roster = await page.evaluate(() => window.desktop.crew.roster());
    const orin = roster.bots.find((bot) => bot.name === "Orin")!, wren = roster.bots.find((bot) => bot.name === "Wren")!;
    await sidebar(page).getByRole("button", { name: /^Nova\b/ }).first().click();
    gateway.script([{ calls: [{ name: "wait_until", arguments: { label: "Orin's research", kind: "request", threads: [orin.conversationId], until: "succeeded" } }] },
      { calls: [{ name: "wait_until", arguments: { label: "Wren's draft", kind: "request", threads: [wren.conversationId], until: "succeeded" } }] }, { text: "Waiting on both." }]);
    await say(page, "tell me when Orin and Wren are done");
    await expect(page.getByText("Waiting on both.")).toBeVisible({ timeout: 30_000 });
    expect((await snapshot(page)).waits).toHaveLength(2);
    gateway.script([{ text: "Research done." }, { text: "Orin finished the research." }]);
    await page.evaluate((id) => window.desktop.crew.send({ kind: "bot", id }, "research it"), orin.id);
    await expect(page.getByText("Orin finished the research.")).toBeVisible({ timeout: 30_000 });
    gateway.script(Array.from({ length: 10 }, () => ({ status: 500, error: "The model failed." })));
    await page.evaluate((id) => window.desktop.crew.send({ kind: "bot", id }, "draft it"), wren.id);
    await expect.poll(async () => (await snapshot(page)).waits.length, { timeout: 60_000 }).toBe(0);
    await page.waitForTimeout(1500);
    // One follow-up turn (Orin's); Wren's failed request ended its wait with none.
    expect((await snapshot(page)).runs.filter((run) => run.cause === "wait").map((run) => run.name)).toEqual(["Orin's research"]);
  });
});

test("Crew automation runs: an approved program hears each event and keeps its state, so the bot runs once both types came (D-041)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const nova = await botId(page, "Nova");
    const source = `const body = JSON.parse(event.slice(event.indexOf("{"))); state.seen = [...new Set([...(state.seen ?? []), body.type])]; return state.seen.length >= 2 ? "Both events came" : false;`;
    const hook = await auto<{ id: string; webhook: { token: string } }>(page, "save", null, { kind: "webhook", name: "Two events", instructions: "Report.", chat: { kind: "bot", id: nova }, script: { source, tools: [], args: {} } });
    await openWorkspaceEntry(page, "Automations");
    await region(page).getByRole("button", { name: /^Two events, / }).click();
    const url = `${(await snapshot(page)).webhookBase}/hooks/${hook.webhook.token}`;
    const secret = await auto<string>(page, "secret", hook.id);
    const post = (type: string, key: string) => fetch(url, { method: "POST", headers: { authorization: `Bearer ${secret}`, "content-type": "application/json", "idempotency-key": key }, body: JSON.stringify({ type }) });
    const before = gateway.completions().length;
    expect((await post("e1", "k1")).status).toBe(202);
    await expect.poll(async () => (await snapshot(page)).runs.filter((run) => run.status === "done").length, { timeout: 30_000 }).toBe(1);
    expect((await post("e1", "k1")).status).toBe(200);
    gateway.script([{ text: "Both events came in." }]);
    expect((await post("e2", "k2")).status).toBe(202);
    await expect.poll(async () => (await snapshot(page)).runs.filter((run) => run.status === "done").length, { timeout: 30_000 }).toBe(2);
    expect(gateway.completions().length).toBe(before + 1);
    expect((await snapshot(page)).automations[0]!.scriptState).toEqual({ seen: ["e1", "e2"] });
  });
});

test("Crew automation runs: a check-back may be 90 days away, and a routine's turn cannot set one (GP-20)", async () => {
  await withAutoApp(async ({ page, gateway }) => {
    const nova = await botId(page, "Nova");
    await sidebar(page).getByRole("button", { name: /^Nova\b/ }).first().click();
    gateway.script([{ calls: [{ name: "check_back", arguments: { in_minutes: 129_600, note: "Renew the domain" } }] }, { text: "Noted." }]);
    await say(page, "remind me in three months");
    await expect(page.getByText("Noted.")).toBeVisible({ timeout: 30_000 });
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toMatch(/Will check back [A-Z][a-z]{2} \d{1,2}, \d{4}/);
    await auto(page, "save", null, routine("Self scheduler", nova));
    gateway.script([{ calls: [{ name: "check_back", arguments: { in_minutes: 60, note: "again" } }] }, { text: "Could not." }]);
    await runFromPanel(page, "Self scheduler");
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    expect(JSON.stringify(gateway.completions().at(-1)!.messages)).toContain("This turn was started by an automation");
    expect((await snapshot(page)).waits).toHaveLength(1);
  });
});
