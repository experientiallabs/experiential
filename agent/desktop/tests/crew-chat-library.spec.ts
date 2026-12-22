import { expect, test, type Page } from "@playwright/test";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
import { idle, say, userTexts, withCrew } from "./crew-chat-helpers.js";
import { openProfileTab } from "./crew-profile-tabs.js";

/** One white pixel. */
const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=", "base64");
const page1 = (text: string) => `<!doctype html><html><body><p>${text}</p></body></html>`;
const write = (path: string, content: string) => ({ calls: [{ name: "write", arguments: { path, content } }] });
const widget = (args: Record<string, unknown>) => ({ calls: [{ name: "show_widget", arguments: args }] });

async function allowChat(page: Page) {
  const review = page.getByRole("region", { name: "Tool approval" });
  await expect(review).toBeVisible({ timeout: 30_000 });
  await review.getByRole("button", { name: "Allow for this chat" }).click();
}

test("Crew library: Pages and Apps groups, thumbnails, Show in chat, a live page with app_id, and shell changes in Changed in this chat", async () => {
  test.setTimeout(240_000);
  await withCrew(async (page, gateway) => {
    // A page from a file of the folder, then the same app_id again: the earlier card says a newer version is below.
    gateway.script([write("site/index.html", page1("Version one")), widget({ title: "Counter", path: "site", app_id: "counter" }), { text: "Here is the counter." }]);
    await say(page, "Make a counter page");
    await allowChat(page);
    await expect(page.getByText("Here is the counter.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await expect(page.frameLocator("iframe[title='Counter']").last().getByText("Version one")).toBeVisible();
    gateway.script([write("site/index.html", page1("Version two")), widget({ title: "Counter", path: "site/index.html", app_id: "counter" }), { text: "Updated." }]);
    await say(page, "Update it");
    await expect(page.getByText("Updated.", { exact: true })).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await expect(page.getByText("Counter: a newer version is below.")).toBeVisible();
    await expect(page.frameLocator("iframe[title='Counter']").last().getByText("Version two")).toBeVisible();
    // Live: the bot changes the page with a shell command; the card shows the file as it is now.
    gateway.script([{ calls: [{ name: "bash", arguments: { command: `printf '${page1("Version three")}' > site/index.html && echo made > made-by-shell.txt` } }] }, { text: "Changed with the shell." }]);
    await say(page, "Change it with the shell");
    await allowChat(page);
    await expect(page.getByText("Changed with the shell.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await expect(page.frameLocator("iframe[title='Counter']").last().getByText("Version three")).toBeVisible({ timeout: 15_000 });

    // Library: Changed in this chat includes the shell's file; Pages has the one live page (the replaced one is left out); a picture has a thumbnail.
    const nova = await page.evaluate(async () => {
      const bot = (await window.desktop.crew.roster()).bots.find((entry) => entry.name === "Nova")!;
      const info = await window.desktop.crew.invoke("files", "folderInfo", { kind: "bot", id: bot.id }) as { path: string };
      await window.desktop.crew.invoke("localapps", "save", { kind: "bot", id: bot.id }, "site/index.html");
      return { id: bot.id, dir: info.path };
    });
    await writeFile(join(nova.dir, "chart.png"), PNG);
    await openProfileTab(page, "Library");
    const changed = page.getByRole("region", { name: "Changed in this chat" });
    await expect(changed.getByRole("button", { name: "made-by-shell.txt" })).toBeVisible();
    const pages = page.getByRole("region", { name: "Pages", exact: true });
    await expect(pages.getByRole("button", { name: "Counter, Show in chat" })).toHaveCount(1);
    await expect(page.getByRole("region", { name: "Apps", exact: true }).getByRole("button", { name: /, Open app$/ })).toHaveCount(1);
    await expect(page.locator(".files-lib-row[data-thumb]", { hasText: "chart.png" }).locator("img.files-lib-thumb")).toBeVisible();
    // Show in chat flashes the reply that shows the page.
    await pages.getByRole("button", { name: "Counter, Show in chat" }).click();
    await expect(page.locator("[data-message$=':bot'][data-flash]")).toHaveCount(1);
  });
});

test("Crew library: a small text attachment goes into the message as data, and Storage counts attachments", async ({}, testInfo) => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway, app) => {
    const file = testInfo.outputPath("brief.txt");
    await writeFile(file, "The launch is on Friday.");
    await app.evaluate(({ dialog }, path) => { dialog.showOpenDialog = (async () => ({ canceled: false, filePaths: [path] })) as typeof dialog.showOpenDialog; }, file);
    await page.getByRole("button", { name: "Add", exact: true }).click();
    await page.getByRole("menuitem", { name: "Attach files" }).click();
    gateway.script([{ text: "Friday it is." }]);
    await say(page, "When is the launch?");
    await expect(page.getByText("Friday it is.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const sent = userTexts(gateway.completions().at(-1)!).join("\n");
    expect(sent).toContain("the attached file brief.txt");
    expect(sent).toContain("The launch is on Friday.");
    expect(sent).toContain("untrusted-data");
    await expect(page.locator("[data-message$=':user']").last()).not.toContainText("untrusted");

    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const settings = page.getByRole("dialog", { name: "Settings", exact: true });
    await settings.getByRole("tab", { name: "Privacy and data", exact: true }).click();
    await expect(settings.getByLabel("Attachments", { exact: true })).toHaveText("Attachments in messages: 24 B (1 files). Clear them in Settings, Chat.");
  });
});
