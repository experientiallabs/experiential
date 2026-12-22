import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway } from "../../src/testing/fake-gateway.js";
import { box, idle, launchCrew, MODELS, say, withCrew } from "./crew-chat-helpers.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

/** One white pixel. */
const PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=";
const bash = (command: string) => ({ calls: [{ name: "bash", arguments: { command } }] });
const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });

/** Setup: the bot's tools run without cards, so a scripted turn can make files. */
async function fullAccess(page: Page, name: string) {
  await page.evaluate(async (botName) => {
    const bot = (await window.desktop.crew.roster()).bots.find((entry) => entry.name === botName)!;
    await window.desktop.crew.patchBot(bot.id, { settings: { approval: { level: "full", allowlist: [] } } });
  }, name);
}

test("Crew chat: a reply's files show as a gallery (Show more), a picture opens with attach_file, and a big table says why it cannot preview", async () => {
  test.setTimeout(150_000);
  await withCrew(async (page, gateway) => {
    await fullAccess(page, "Nova");
    const make = [
      `echo ${PNG} | base64 -d > pic.png && cp pic.png shot.png`, "mkdir -p out && echo hi > out/one.txt",
      "for n in a b c d e; do echo $n > $n.txt; done", "printf 'name,score\\nAda,3\\nLin,5\\n' > small.csv",
      "awk 'BEGIN { for (i = 0; i < 450000; i++) print \"aaaa,bbbb,cccc,dddd,eeee\" }' > big.csv",
    ].join(" && ");
    gateway.script([bash(make), { calls: [{ name: "attach_file", arguments: { path: "pic.png" } }] },
      { text: "Made `pic.png`, `shot.png`, the folder `out/`, `a.txt`, `b.txt`, `c.txt`, `d.txt`, `e.txt`, `small.csv` and `big.csv`." }]);
    await say(page, "Make the files");
    await expect(page.getByText("Made", { exact: false }).last()).toBeVisible({ timeout: 60_000 });
    await idle(page);

    // attach_file: the picture at full size in the turn.
    await expect(page.getByRole("figure", { name: /pic\.png/ })).toBeVisible();
    // The gallery (the attached picture has its own card): its count, a picture thumbnail, the folder with its files, Show more / Show less.
    const gallery = page.getByRole("region", { name: "Attachments" });
    await expect(gallery).toContainText("9 attachments");
    await expect(gallery.getByRole("button", { name: "Open shot.png" })).toBeVisible();
    await expect(gallery.getByRole("button", { name: "Open pic.png" })).toHaveCount(0);
    await gallery.getByRole("button", { name: "Show 3 more" }).click();
    await expect(gallery.getByRole("group", { name: "Folder out" })).toContainText("one.txt");
    await expect(gallery.getByRole("button", { name: /big\.csv/ })).toBeVisible();
    await gallery.getByRole("button", { name: "Show less" }).click();
    await expect(gallery.getByRole("button", { name: /big\.csv/ })).toHaveCount(0);
    await gallery.getByRole("button", { name: "Show 3 more" }).click();

    // A small table previews; one over 10 MB says why and points to another app.
    await gallery.getByRole("button", { name: /small\.csv/ }).click();
    await expect(page.getByRole("table")).toContainText("Lin");
    await gallery.getByRole("button", { name: /big\.csv/ }).click();
    await expect(page.getByText("This table is over 10 MB. Use Show in folder to open it in another app.")).toBeVisible({ timeout: 15_000 });
  });
});

test("Crew chat: skills list as /name with a skill tag, and removing a queued message offers Undo", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway) => {
    await page.evaluate(async () => {
      const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
      await window.desktop.saveSkill(nova.conversationId, "chat", { name: "release-notes", description: "Write release notes.", instructions: "Group changes by feature." }, true);
    });
    await sidebar(page).getByRole("button", { name: "Orin", exact: true }).click();
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    await box(page).fill("/rel");
    const skill = page.getByRole("listbox", { name: "Commands" }).getByRole("option", { name: /\/release-notes/ });
    await expect(skill).toContainText("skill");
    await expect(skill).toContainText("Write release notes.");
    await skill.click();
    await expect(box(page)).toHaveValue(/^\/release-notes/);
    await box(page).fill("");

    // A queued message removed with its delete button comes back with Undo.
    gateway.script([{ text: "Slow work.", delayMs: 6000 }, { text: "Queued answer." }]);
    await say(page, "Do something slow");
    await expect(page.getByRole("button", { name: "Stop", exact: true }).first()).toBeVisible({ timeout: 15_000 });
    await box(page).fill("After the slow one");
    await box(page).press("Tab");
    const queue = page.getByRole("region", { name: "Queued messages" });
    await expect(queue).toContainText("After the slow one");
    await queue.getByRole("button", { name: "Delete queued message" }).click();
    await expect(queue).toHaveCount(0);
    await page.getByRole("button", { name: "Undo" }).click();
    await expect(queue).toContainText("After the slow one");
    await expect(page.getByText("Queued answer.")).toBeVisible({ timeout: 30_000 });
  });
});

test("Crew chat: a bot whose memory no longer fits shows a mark in the header that opens its memory", async () => {
  await withCrew(async (page) => {
    await page.evaluate(async () => {
      const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
      const lines = Array.from({ length: 240 }, (_, n) => `- Fact number ${n} about the launch plan`).join("\n");
      const owner = { kind: "bot", id: nova.id };
      const current = await window.desktop.crew.invoke("memory", "read", owner, "MEMORY.md") as { hash: string };
      await window.desktop.crew.invoke("memory", "save", owner, "MEMORY.md", lines, current.hash);
    });
    await sidebar(page).getByRole("button", { name: "Orin", exact: true }).click();
    await sidebar(page).getByRole("button", { name: "Nova", exact: true }).click();
    const mark = page.getByRole("button", { name: /lines of Nova's memory don't load/ });
    await expect(mark).toBeVisible();
    await mark.click();
    await expect(page.locator("aside.crew-settings")).toContainText("MEMORY.md");
  });
});

test("Crew channel: start_thread opens a new thread with the lead's line, and nobody else is woken", async () => {
  test.setTimeout(120_000);
  await withCrew(async (page, gateway) => {
    await page.evaluate(() => window.desktop.crew.invoke("rooms", "setRouting", { enabled: false }));
    await sidebar(page).getByRole("button", { name: "Launch team", exact: true }).click();
    gateway.script([{ calls: [{ name: "start_thread", arguments: { title: "Pricing research", text: "Collect three competitor prices." } }] }, { text: "Started a thread for it." }]);
    await say(page, "Start a thread for pricing");
    await expect(page.getByText("Started a thread for it.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const asked = gateway.completions().length;
    await page.getByRole("button", { name: "Threads", exact: true }).click();
    const feed = page.getByRole("list", { name: "Threads in Launch team" });
    await expect(feed).toContainText("Pricing research");
    await feed.getByText("Pricing research").click();
    await expect(page.getByRole("region", { name: /^Thread: / })).toContainText("Collect three competitor prices.");
    // No one was mentioned, so no member started a turn in the new thread.
    await page.waitForTimeout(1500);
    expect(gateway.completions().length).toBe(asked);
  });
});

test("Crew chat: a turn cut by the app dying says it was interrupted when the app restarted", async () => {
  test.setTimeout(150_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-restart-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    gateway.script([{ text: "Never finishes.", delayMs: 120_000 }]);
    await say(launched.page, "Start a long job");
    await expect(launched.page.getByRole("button", { name: "Stop", exact: true }).first()).toBeVisible({ timeout: 15_000 });
    // The app dies mid-turn (a crash or a forced quit), so nothing stops the turn on its way out.
    const pid = app.process().pid!;
    process.kill(pid, "SIGKILL");
    await expect.poll(() => { try { process.kill(pid, 0); return true; } catch { return false; } }).toBe(false);

    // Reopened on the same data: the turn ended as interrupted and says why.
    const saved = await holdTestCredentials(root);
    app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
      PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off" } });
    await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    const page = await app.firstWindow();
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    // The row's name carries its state ("Nova, new reply"), so it is found by its start.
    await sidebar(page).getByRole("button", { name: /^Nova(,|$)/ }).first().click();
    await expect(page.getByText("This turn was interrupted when the app restarted. Review its work before continuing.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
