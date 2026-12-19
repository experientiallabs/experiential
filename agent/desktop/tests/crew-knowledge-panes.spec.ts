import { expect, test, type Page } from "@playwright/test";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { idle, say, withCrew } from "./crew-chat-helpers.js";
import { openBotSettings, openProfileTab, openWorkView } from "./crew-profile-tabs.js";

const shotDir = process.env.CREW_SHOTS;
async function shot(page: Page, name: string) {
  if (!shotDir) return;
  await mkdir(shotDir, { recursive: true });
  await page.screenshot({ path: `${shotDir}/${name}.png` });
}
// A 2x2 PNG.
const DOT = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAEElEQVR4nGMQaDgARAwQCgAiDgVBf4VLswAAAABJRU5ErkJggg==", "base64");

/** Points Nova's folder at a project folder holding pictures, a clip, a sound, files and a folder. */
async function novaFolder(page: Page): Promise<string> {
  const folder = await mkdtemp(join(tmpdir(), "crew-attach-e2e-"));
  await mkdir(join(folder, "out", "frames"), { recursive: true });
  await writeFile(join(folder, "out", "chart.png"), DOT);
  await writeFile(join(folder, "out", "chart2.png"), DOT);
  await writeFile(join(folder, "out", "clip.mp4"), "not a real clip");
  await writeFile(join(folder, "out", "voice.mp3"), "not real audio");
  await writeFile(join(folder, "notes.md"), "# Notes\n\nShip on Friday.\n");
  await writeFile(join(folder, "out", "budget.csv"), "item,cost\nads,120\n");
  for (let index = 0; index < 14; index += 1) await writeFile(join(folder, "out", "frames", `f${String(index).padStart(2, "0")}.png`), DOT);
  await page.evaluate(async (path) => {
    const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
    await window.desktop.crew.setFolder({ kind: "bot", id: nova.id }, { kind: "project", path });
  }, folder);
  return folder;
}

test("Crew attachments: a reply's files show under it; pictures step beside the chat and files open in the pane", async () => {
  let folder = "";
  try {
    await withCrew(async (page, gateway) => {
      folder = await novaFolder(page);
      gateway.script([{ text: "Done. Charts: ![Revenue](out/chart.png) and `out/chart2.png`. The clip is out/clip.mp4, the read-out out/voice.mp3, notes in `notes.md`, numbers in out/budget.csv, frames in `out/frames/`. Also see out/missing.png and ../secret.txt." }]);
      await say(page, "Make the weekly pack");
      await idle(page);

      const gallery = page.getByRole("region", { name: "Attachments" });
      await expect(gallery.getByText("7 attachments")).toBeVisible({ timeout: 15_000 });
      // Six show; the rest behind "Show 1 more".
      await expect(gallery.getByRole("group", { name: "Folder out/frames" })).toHaveCount(0);
      await gallery.getByRole("button", { name: "Show 1 more" }).click();
      const frames = gallery.getByRole("group", { name: "Folder out/frames" });
      await expect(frames.getByRole("button", { name: "f00.png" })).toBeVisible();
      await expect(frames.getByText("Only the first files are listed")).toBeVisible();
      await expect(gallery.getByRole("button", { name: "Show less" })).toBeVisible();
      await expect(gallery.getByRole("button", { name: "Load video" })).toBeVisible();
      await expect(gallery.getByRole("button", { name: "Play voice.mp3" })).toBeVisible();
      await expect(gallery.getByText("missing.png")).toHaveCount(0);
      await expect(gallery.getByText("secret.txt")).toHaveCount(0);
      await expect(gallery.getByRole("button", { name: "Open chart.png" }).locator("img")).toBeVisible();
      await shot(page, "attachments-light");
      await page.emulateMedia({ colorScheme: "dark" });
      await shot(page, "attachments-dark");
      await page.emulateMedia({ colorScheme: "light" });

      // A picture opens beside the chat and steps through the reply's pictures and clips.
      await gallery.getByRole("button", { name: "Open chart.png" }).click();
      let pane = page.getByRole("complementary", { name: "chart.png" });
      await expect(pane.getByText("1 of 3")).toBeVisible();
      await expect(pane.getByRole("button", { name: "Open original" })).toBeVisible();
      await pane.getByRole("button", { name: "Next" }).click();
      pane = page.getByRole("complementary", { name: "chart2.png" });
      await expect(pane.getByText("2 of 3")).toBeVisible();
      await expect(pane.getByRole("button", { name: "Next" })).toBeFocused();
      await pane.getByRole("button", { name: "Open original" }).click();
      await shot(page, "media-beside-light");
      await page.emulateMedia({ colorScheme: "dark" });
      await shot(page, "media-beside-dark");
      await page.emulateMedia({ colorScheme: "light" });
      await page.setViewportSize({ width: 780, height: 700 });
      await shot(page, "media-beside-780");
      await page.setViewportSize({ width: 1280, height: 800 });

      // A file opens in the same pane (one per chat), and a folder's file too.
      await gallery.getByRole("button", { name: /^notes\.md/ }).click();
      const file = page.getByRole("complementary", { name: "notes.md" });
      await expect(file.getByText("Ship on Friday.")).toBeVisible();
      await expect(page.getByRole("complementary", { name: "chart2.png" })).toHaveCount(0);
      await frames.getByRole("button", { name: "f01.png" }).click();
      await expect(page.getByRole("complementary", { name: "f01.png" }).getByRole("img", { name: "f01.png" })).toBeVisible();
      await page.getByRole("complementary", { name: "f01.png" }).getByRole("button", { name: "Close preview" }).click();
      await expect(page.getByRole("complementary", { name: "f01.png" })).toHaveCount(0);
    });
  } finally {
    if (folder) await rm(folder, { recursive: true, force: true });
  }
});

test("Crew bot panel: what it is doing in the panel, configuration in its settings, work views on the Workspace", async () => {
  await withCrew(async (page) => {
    const panel = page.getByRole("complementary", { name: "Nova panel" });
    await expect(panel).toBeVisible();
    // The panel is about what the bot is doing: Activity, Threads and Files, nothing behind More.
    await expect(panel.getByRole("tab")).toHaveText(["Activity", "Threads", "Files"]);
    await expect(panel.locator(".ui-tab-more:not([tabindex='-1'])")).toHaveCount(0);
    await shot(page, "profile-tabs-light");

    // Files holds the Files feature's library (working folder, team files).
    await openProfileTab(page, "Files");
    await expect(panel.getByText("Can edit team files")).toBeVisible();

    // Configuration lives in the bot's settings, a few pages of sections; skills among them.
    const settings = page.locator("aside.crew-settings");
    for (const name of ["Overview", "Voice", "Tools", "Memory", "Connectors", "API", "Sharing", "Usage"]) {
      await openBotSettings(page, name);
      await expect(settings.getByRole("region", { name, exact: true })).toBeVisible();
    }
    await openBotSettings(page, "Skills");
    await expect(settings.getByRole("region", { name: "Skills", exact: true }).getByRole("button", { name: "Manage skills" })).toBeVisible();

    // Work views open from the panel's menu on the Workspace, filtered to the bot.
    await openWorkView(page, "Board");
    await expect(page.getByRole("region", { name: "Board", exact: true })).toBeVisible();
    await page.keyboard.press("Escape");
    // And from Cmd+K.
    await page.keyboard.press("ControlOrMeta+K");
    const commands = page.getByRole("dialog", { name: "Command palette" });
    await commands.getByRole("combobox").fill("Open Data for Nova");
    await commands.getByRole("option", { name: "Open Data for Nova", exact: true }).click();
    const data = page.getByRole("region", { name: "Data for Nova" });
    await expect(data).toBeVisible();
    await data.getByRole("button", { name: "Back to chat" }).click();
    await expect(data).toHaveCount(0);

    // The palette's Skills command opens the Skill Finder.
    await page.keyboard.press("ControlOrMeta+K");
    const palette = page.getByRole("dialog", { name: "Command palette" });
    await palette.getByRole("combobox").fill("skill finder");
    await expect(palette.getByRole("option", { name: "Skills" })).toBeVisible();
    await palette.getByRole("combobox").press("Enter");
    await expect(page.getByRole("region", { name: "Skill Finder" })).toBeVisible();
  });
});
