import { expect, test, type Page } from "@playwright/test";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { openBotSettings, openChannelSettings, openProfileTab } from "./crew-profile-tabs.js";
import { botNamed, idle, read, row, send, sidebar, withCrew } from "./crew-knowledge-helpers.js";

async function chatMenu(page: Page, name: string, item: string) {
  await sidebar(page).getByRole("button", { name: `${name} actions` }).click();
  await page.getByRole("menuitem", { name: "More", exact: true }).click();
  await page.getByRole("menuitem", { name: item, exact: true }).click();
}

test("the memory editor keeps its own Overwrite with mine as saved, and a concurrent change only as a notice", async () => {
  await withCrew(async ({ page, mem }) => {
    await row(page, "Nova").click();
    const nova = await botNamed(page, "Nova");
    await openBotSettings(page, "Memory");
    // A topic opens in the file editor with an explicit Save (Edit as text is the autosaved page).
    await page.locator(".memory-advanced > summary").click();
    await page.getByRole("textbox", { name: "New topic name" }).fill("Clients");
    await page.getByRole("region", { name: "Topics" }).getByRole("button", { name: "Add" }).click();
    const area = page.getByRole("textbox", { name: "Topic clients text" });
    await area.fill("Mine wins\n");
    // Another writer (the bot, a second window) changes the file meanwhile.
    const elsewhere = (text: string) => page.evaluate(async ({ id, text }) => {
      const owner = { kind: "bot" as const, id };
      const file = await window.desktop.crew.invoke("memory", "read", owner, "topics/clients.md") as { text: string; hash: string };
      await window.desktop.crew.invoke("memory", "save", owner, "topics/clients.md", `${file.text}${text}\n`, file.hash);
    }, { id: nova.id, text });
    await elsewhere("Written elsewhere");
    const notice = page.getByRole("alert").filter({ hasText: "Topic clients changed while you were editing." });
    await page.getByRole("button", { name: "Save", exact: true }).click();
    await notice.getByRole("button", { name: "Overwrite with mine" }).click();
    await expect(page.locator(".memory-editor [role=status]")).toHaveText("Saved");
    await page.waitForTimeout(800);
    await expect(notice).toHaveCount(0);
    expect(await read(join(mem, "bots", nova.id, "topics", "clients.md"))).toBe("Mine wins\n");
    // Reload keeps the draft below so nothing is lost.
    await area.fill("Second draft\n");
    await elsewhere("Second outside write");
    await page.getByRole("button", { name: "Save", exact: true }).click();
    await notice.getByRole("button", { name: "Reload" }).click();
    await expect(area).toHaveValue(/Second outside write/);
    await expect(page.locator(".memory-kept pre")).toHaveText("Second draft\n");
  });
});

test("a team note edited while it changes stays open with a notice; Keep mine saves, Reload latest shows theirs", async () => {
  await withCrew(async ({ page }) => {
    await row(page, "Launch team").click();
    const channel = (await page.evaluate(() => window.desktop.crew.roster())).channels[0]!;
    await openChannelSettings(page, "Memory");
    const team = page.getByRole("region", { name: "Team memory" });
    for (const fact of ["Budget owner is Dana", "Launch is on March 3"]) {
      await team.getByRole("textbox", { name: "New team note" }).fill(fact);
      await team.getByRole("button", { name: "Add" }).click();
      await expect(team).toContainText(fact);
    }
    const change = (from: string, to: string) => page.evaluate(async ([id, before, after]) => {
      const data = await window.desktop.crew.invoke("memory", "team", id) as { entries: { line: string; text: string }[] };
      const line = data.entries.find((entry) => entry.text === before)!.line;
      await window.desktop.crew.invoke("memory", "edit", { kind: "channel", id }, "MEMORY.md", line, { text: after });
    }, [channel.id, from, to] as const);

    await team.getByRole("button", { name: "Edit: Budget owner is Dana" }).click();
    const edit = team.getByRole("textbox", { name: "Edit note" });
    await edit.fill("Budget owner is Lee");
    await change("Budget owner is Dana", "Budget owner is Sam");
    const notice = team.getByRole("alert").filter({ hasText: "This note changed while you were editing." });
    await expect(notice).toBeVisible();
    await expect(edit).toHaveValue("Budget owner is Lee");
    await notice.getByRole("button", { name: "Keep mine" }).click();
    await expect(team).toContainText("Budget owner is Lee");
    await expect(team).not.toContainText("Budget owner is Sam");

    await team.getByRole("button", { name: "Edit: Launch is on March 3" }).click();
    await team.getByRole("textbox", { name: "Edit note" }).fill("Launch is on March 9");
    await change("Launch is on March 3", "Launch is on March 10");
    await notice.getByRole("button", { name: "Reload latest" }).click();
    await expect(team.getByRole("textbox", { name: "Edit note" })).toHaveValue("Launch is on March 10");
    await team.getByRole("textbox", { name: "Edit note" }).press("Escape");
    await expect(team).toContainText("Launch is on March 10");
  });
});

test("a chat's notes open from its menu, the Activity row says what the bot remembers, and a heavy memory says so beside the notes", async () => {
  await withCrew(async ({ page, gateway, mem }) => {
    await row(page, "Nova").click();
    gateway.script([{ calls: [{ name: "memory_update", arguments: { action: "add", scope: "thread", text: "Use metric units" } }] }, { text: "Noted for this chat." }]);
    await send(page, "Use metric units here");
    await expect(page.getByText("Noted for this chat.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await chatMenu(page, "Nova", "Memory");
    await expect(page.getByRole("textbox", { name: "Notes for this conversation text" })).toHaveValue(/Use metric units/);

    // The Activity row: nothing yet for a fresh bot, the count once it has notes, Off with memory off.
    await row(page, "Wren").click();
    await openProfileTab(page, "Activity");
    const remembers = page.getByRole("button", { name: /^What it remembers/ });
    await expect(remembers).toContainText("Nothing yet");
    const wren = await botNamed(page, "Wren");
    await page.evaluate((id) => window.desktop.crew.invoke("memory", "add", { kind: "bot", id }, "Likes short answers"), wren.id);
    await expect(remembers).toContainText("1 note");
    await page.evaluate((id) => window.desktop.crew.invoke("memory", "setEnabled", id, false), wren.id);
    await row(page, "Nova").click();
    await row(page, "Wren").click();
    await openProfileTab(page, "Activity");
    await expect(remembers).toContainText("Off");
    await remembers.click();
    await expect(page.locator("aside.crew-settings").getByRole("region", { name: "Memory", exact: true })).toBeVisible();

    // Heavy: a long MEMORY.md and About you. The line and its Tidy memory show without opening Advanced.
    const nova = await botNamed(page, "Nova");
    await mkdir(join(mem, "person"), { recursive: true });
    await writeFile(join(mem, "person", "ABOUT.md"), `${"The person likes detail. ".repeat(240)}\n`);
    await writeFile(join(mem, "bots", nova.id, "MEMORY.md"), Array.from({ length: 70 }, (_, index) => `- 2026-12-01 Fact number ${index}: ${"x".repeat(80)}`).join("\n") + "\n");
    await row(page, "Nova").click();
    await openBotSettings(page, "Memory");
    const settings = page.locator("aside.crew-settings");
    await expect(settings.getByText("This bot loads a lot every turn.", { exact: false })).toBeVisible();
    gateway.script([{ text: "{}", delayMs: 2500 }]);
    await settings.getByRole("button", { name: "Tidy memory" }).click();
    await expect(settings.getByRole("button", { name: "Tidying..." })).toBeVisible();
  });
});

test("a new profile meets the chat menu's Memory once a bot first remembers something", async () => {
  await withCrew(async ({ page, gateway }) => {
    await row(page, "Nova").click();
    await sidebar(page).getByRole("button", { name: "Nova actions" }).click();
    await page.getByRole("menuitem", { name: "More", exact: true }).click();
    await expect(page.getByRole("menuitem", { name: "Memory", exact: true })).toHaveCount(0);
    await page.keyboard.press("Escape");
    await page.keyboard.press("Escape");
    gateway.script([{ calls: [{ name: "memory_update", arguments: { action: "add", text: "The user prefers short answers" } }] }, { text: "Remembered." }]);
    await send(page, "Keep answers short");
    await expect(page.getByText("Remembered.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await chatMenu(page, "Nova", "Memory");
    await expect(page.locator("aside.crew-settings").getByRole("region", { name: "Memory", exact: true })).toBeVisible();
  }, { staged: true });
});
