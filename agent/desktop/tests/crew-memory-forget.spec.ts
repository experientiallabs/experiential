import { expect, test, type Page } from "@playwright/test";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { openBotSettings } from "./crew-profile-tabs.js";
import { appSettings, botNamed, idle, input, read, row, send, sidebar, withCrew } from "./crew-knowledge-helpers.js";

const owner = (id: string) => ({ kind: "bot" as const, id });
const settings = (page: Page) => page.locator("aside.crew-settings");
const userOf = (body: Record<string, unknown>) => JSON.stringify((body.messages as { role: string; content: unknown }[]).filter((message) => message.role === "user").at(-1)?.content ?? "");
async function openAdvanced(page: Page) {
  await openBotSettings(page, "Memory");
  await page.locator(".memory-advanced > summary").click();
}

test("forget reaches a topic as well as MEMORY.md, each an undoable change; the day's log names the tools and takes edits while it grows", async () => {
  await withCrew(async ({ page, gateway, mem }) => {
    await row(page, "Nova").click();
    const nova = await botNamed(page, "Nova");
    await page.evaluate(async (id) => {
      const bot = { kind: "bot" as const, id };
      await window.desktop.crew.invoke("memory", "add", bot, "Acme is our biggest client");
      const path = await window.desktop.crew.invoke("memory", "newTopic", id, "Clients") as string;
      const file = await window.desktop.crew.invoke("memory", "read", bot, path) as { text: string; hash: string };
      await window.desktop.crew.invoke("memory", "save", bot, path, `${file.text}- Acme pays net 30\n- Zed pays on receipt\n`, file.hash);
    }, nova.id);

    gateway.script([
      { calls: [{ name: "memory_update", arguments: { action: "remove", text: "Acme" } }] },
      { calls: [{ name: "memory_log", arguments: { text: "Forgot Acme as asked" } }] },
      { text: "Done, Acme is forgotten." },
    ]);
    await send(page, "Forget everything about Acme");
    await expect(page.getByText("Done, Acme is forgotten.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await expect(page.getByLabel("Memory", { exact: true }).first()).toContainText("Forgot from memory, topic clients");
    expect(await read(join(mem, "bots", nova.id, "MEMORY.md"))).not.toContain("Acme");
    expect(await read(join(mem, "bots", nova.id, "topics", "clients.md"))).toBe("# Clients\n- Zed pays on receipt\n");

    await openAdvanced(page);
    const changes = page.getByRole("region", { name: "Changes" });
    await expect(changes.getByRole("button", { name: "Undo: Nova removed 1 line from MEMORY.md" })).toBeVisible();
    const topicUndo = changes.getByRole("button", { name: "Undo: Nova removed 1 line from topic clients" });
    await expect(topicUndo).toBeVisible();
    await topicUndo.click();
    await expect.poll(() => read(join(mem, "bots", nova.id, "topics", "clients.md"))).toContain("Acme pays net 30");

    // The log line names the tools the turn used.
    const logs = page.getByRole("region", { name: "Daily logs" });
    await logs.locator(".memory-row-open").first().click();
    const log = settings(page).locator("textarea");
    await expect(log).toHaveValue(/Finished a turn in a direct chat \(used memory_update, memory_log\)/);
    await expect(log).toHaveValue(/Forgot Acme as asked/);

    // Editing the log while another turn appends a line: Save keeps both, with no conflict.
    await log.fill(`${await log.inputValue()}- my own line\n`);
    gateway.script([{ text: "Second turn." }]);
    await send(page, "Anything else?");
    await expect(page.getByText("Second turn.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await settings(page).getByRole("button", { name: "Save", exact: true }).click();
    await expect(settings(page).locator(".memory-editor [role=status]")).toHaveText("Saved");
    await expect(page.getByRole("alert").filter({ hasText: "changed while you were editing" })).toHaveCount(0);
    const day = (await readFile(join(mem, "bots", nova.id, "log", `${await page.evaluate(() => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; })}.md`), "utf8"));
    expect(day).toContain("- my own line");
    expect(day.match(/Finished a turn/g)?.length).toBe(2);
  });
});

test("a fact removed from About you is not proposed again by upkeep", async () => {
  await withCrew(async ({ app, page, gateway, mem }) => {
    await row(page, "Nova").click();
    const pending = join(mem, "capture-pending.json");
    const capture = async (text: string) => {
      gateway.script([{ text: "Noted." }]);
      await send(page, text);
      await expect(page.getByText("Noted.").last()).toBeVisible({ timeout: 30_000 });
      await idle(page);
      await expect.poll(async () => (await read(pending)).includes("\"botId\"")).toBe(true);
      gateway.script([{ text: JSON.stringify({ facts: [{ text: "Is vegetarian", quote: "I'm vegetarian", core: true, about_person: true }] }) }]);
    };
    await capture("I'm vegetarian, by the way.");
    await openAdvanced(page);
    await settings(page).getByRole("button", { name: "Tidy up now" }).click();
    const waiting = page.getByRole("region", { name: "Waiting for you" });
    await waiting.getByRole("button", { name: "Accept" }).click();
    await expect.poll(() => read(join(mem, "person", "ABOUT.md"))).toContain("Is vegetarian");

    const dialog = await appSettings(app, page, "Memory and skills");
    await dialog.getByRole("region", { name: "Added by your bots" }).getByRole("button", { name: "Remove: Is vegetarian" }).click();
    await expect.poll(() => read(join(mem, "person", "ABOUT.md"))).not.toContain("Is vegetarian");
    await page.keyboard.press("Escape");

    await capture("Again: I'm vegetarian.");
    const before = gateway.completions().length;
    await settings(page).getByRole("button", { name: "Tidy up now" }).click();
    await expect.poll(() => gateway.completions().length, { timeout: 30_000 }).toBeGreaterThan(before);
    await expect(settings(page).getByRole("button", { name: "Tidy up now" })).toBeEnabled();
    await expect(page.getByRole("region", { name: "Waiting for you" })).toHaveCount(0);
    expect(await read(join(mem, "person", "ABOUT.md"))).not.toContain("Is vegetarian");
    expect(await read(join(mem, "learned-removed.json"))).toContain("is vegetarian");
  });
});

test("a channel reply that drew on the bot's private chat says so; the private chat itself does not", async () => {
  await withCrew(async ({ page, gateway }) => {
    await row(page, "Nova").click();
    gateway.script([{ text: "Bluebird ships Friday." }]);
    await send(page, "When does Bluebird ship?");
    await expect(page.getByText("Bluebird ships Friday.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await expect(page.getByRole("note").filter({ hasText: "Used notes from your private chat" })).toHaveCount(0);

    await row(page, "Launch team").click();
    gateway.script([{ text: "All on track for the launch." }]);
    await send(page, "What's the status of the launch?");
    await expect(page.getByText("All on track for the launch.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await expect(page.getByRole("note").filter({ hasText: "Used notes from your private chat with Nova" })).toBeVisible();
    expect(gateway.completions().some((body) => userOf(body).includes("Bluebird ships Friday"))).toBe(true);
  }, { routingOff: true });
});

test("propose_profile renames a bot once the person allows it", async () => {
  await withCrew(async ({ page, gateway }) => {
    await row(page, "Nova").click();
    gateway.script([{ calls: [{ name: "propose_profile", arguments: { name: "Nova Prime", title: "Runs the launch", reason: "The person asked." } }] }, { text: "Proposed." }]);
    await send(page, "Call yourself Nova Prime");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: /^Allow/ }).first().click();
    await expect(page.getByText("Proposed.")).toBeVisible({ timeout: 30_000 });
    await expect(sidebar(page).getByRole("button", { name: /^Nova Prime/ }).first()).toBeVisible();
    expect((await botNamed(page, "Nova Prime")).settings.blurb).toBe("Runs the launch");
  });
});

test("Edit as text saves itself; an edit made outside the app shows in Changes with Undo; Open in Obsidian opens the memory folder", async () => {
  await withCrew(async ({ app, page, mem }) => {
    await app.evaluate(({ app: electronApp, shell }) => {
      electronApp.getApplicationNameForProtocol = () => "Obsidian";
      (globalThis as { opened?: string[] }).opened = [];
      shell.openExternal = (async (url: string) => { (globalThis as { opened?: string[] }).opened!.push(url); }) as typeof shell.openExternal;
    });
    await row(page, "Nova").click();
    const nova = await botNamed(page, "Nova");
    const memory = join(mem, "bots", nova.id, "MEMORY.md");
    await openBotSettings(page, "Memory");
    await settings(page).getByRole("button", { name: "Edit as text" }).click();
    const everywhere = settings(page).getByRole("textbox", { name: "Everywhere text" });
    await everywhere.fill("Prefers metric units\n");
    await expect(settings(page).getByRole("region", { name: "Everywhere" }).getByRole("status")).toHaveText("Saved", { timeout: 5_000 });
    expect(await read(memory)).toBe("Prefers metric units\n");
    await expect(settings(page).getByRole("button", { name: "Save", exact: true })).toHaveCount(0);
    // Someone edits the file in another app; the panel notices when it next reads the memory.
    await writeFile(memory, "Prefers imperial units\n");
    await settings(page).getByRole("button", { name: "Back to memory" }).click();
    await page.locator(".memory-advanced > summary").click();
    const changes = page.getByRole("region", { name: "Changes" });
    await expect(changes).toContainText("MEMORY.md changed outside the app");
    await changes.getByRole("button", { name: "Undo: MEMORY.md changed outside the app" }).click();
    await expect.poll(() => read(memory)).toBe("Prefers metric units\n");

    await settings(page).getByRole("button", { name: "Open in Obsidian" }).click();
    await expect.poll(() => app.evaluate(() => (globalThis as { opened?: string[] }).opened ?? [])).toEqual([`obsidian://open?path=${encodeURIComponent(join(mem, "bots", nova.id))}`]);
    await expect(input(page)).toBeVisible();
  });
});
