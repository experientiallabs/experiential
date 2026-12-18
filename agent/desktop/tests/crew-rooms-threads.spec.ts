import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large", "experiential-small", "experiential-medium"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));

async function launchCrew(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.setViewportSize({ width: 1600, height: 1000 });
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
  await page.getByRole("button", { name: "Create this crew" }).click();
  await expect(page.getByRole("heading", { name: "Launch team is ready" })).toBeVisible();
  await page.evaluate(async () => {
    const roster = await window.desktop.crew.roster();
    const models: Record<string, string> = { Nova: "experiential-large", Orin: "experiential-small", Wren: "experiential-medium" };
    for (const bot of roster.bots) await window.desktop.crew.saveBot(bot.id, { name: bot.name, role: bot.role, personality: bot.personality, model: models[bot.name]!, color: bot.color });
    // Thread titles come from the routing model; off here so every completion is a bot's turn.
    await window.desktop.crew.invoke("rooms", "setRouting", { enabled: false });
  });
  return { app, page };
}

type Summary = { conversationId: string; title: string; closedAt?: number; main: boolean };
const threads = (page: Page) => page.evaluate(async () => {
  const channel = (await window.desktop.crew.roster()).channels[0]!;
  return await window.desktop.crew.invoke("rooms", "threads", channel.id) as Summary[];
});
const idle = async (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 30_000 }).toBe(0);

test("Crew channel threads: the feed starts threads, a thread can be renamed, closed, forked and deleted; hand-offs and bot-to-bot channels", async ({}, testInfo) => {
  test.setTimeout(180_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-threads-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    const input = page.getByRole("textbox", { name: "Message" });

    // The main thread first, so a new thread can be checked to start clean.
    gateway.script([{ text: "Main answer." }]);
    await input.fill("main secret topic");
    await input.press("Enter");
    await expect(page.getByText("Main answer.")).toBeVisible({ timeout: 30_000 });
    await idle(page);

    // The feed: a line starts its own thread, in its own conversation.
    await page.getByRole("button", { name: "Threads", exact: true }).click();
    const feed = page.getByRole("list", { name: "Threads in Launch team" });
    await expect(feed).toBeVisible();
    const before = gateway.completions().length;
    gateway.script([{ text: "Thread reply." }]);
    const start = page.getByRole("textbox", { name: "Start a thread" });
    await start.fill("Plan the launch page");
    await start.press("Enter");
    const panel = page.getByRole("region", { name: /^Thread: / });
    await expect(panel.getByText("Thread reply.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const fresh = gateway.completions().slice(before);
    expect(fresh).toHaveLength(1);
    expect(JSON.stringify(fresh[0]!.messages)).toContain("Plan the launch page");
    expect(JSON.stringify(fresh[0]!.messages)).not.toContain("main secret topic");
    await expect.poll(async () => (await threads(page)).length).toBe(2);
    await page.screenshot({ path: testInfo.outputPath("threads-feed.png") });

    // Rename, close and reopen from the thread's menu.
    await panel.getByRole("button", { name: "Thread actions" }).click();
    await page.getByRole("menuitem", { name: "Rename" }).click();
    const title = panel.getByRole("textbox", { name: "Thread title" });
    await title.fill("Launch page");
    await title.press("Enter");
    await expect.poll(async () => (await threads(page)).find((thread) => !thread.main)?.title).toBe("Launch page");
    await panel.getByRole("button", { name: "Thread actions" }).click();
    await page.getByRole("menuitem", { name: "Close thread" }).click();
    await expect(panel.getByText("Closed by you", { exact: false })).toBeVisible();
    await panel.getByRole("button", { name: "Reopen" }).click();
    await expect(panel.getByText("Closed by you", { exact: false })).toHaveCount(0);

    // Fork it, then delete the copy with the app's confirm dialog.
    await panel.getByRole("button", { name: "Thread actions" }).click();
    await page.getByRole("menuitem", { name: "Fork thread" }).click();
    await expect.poll(async () => (await threads(page)).length).toBe(3);
    await panel.getByRole("button", { name: "Thread actions" }).click();
    await page.getByRole("menuitem", { name: "Delete thread" }).click();
    const confirm = page.getByRole("alertdialog");
    await expect(confirm).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("threads-delete-confirm.png") });
    await confirm.getByRole("button", { name: "Delete thread" }).click();
    await expect.poll(async () => (await threads(page)).length).toBe(2);

    // Hand-off chips: waiting on you while the lead asks to delegate, then done.
    await page.getByRole("button", { name: "Conversation", exact: true }).click();
    gateway.script([
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Check three sources.\nDone when: three links", agent: "orin" }] } }] },
      { text: "Orin's sources: a, b and c." },
      { text: "Orin checked the sources." },
    ]);
    await input.fill("Check the sources");
    await input.press("Enter");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review).toBeVisible({ timeout: 30_000 });
    const card = page.getByRole("region", { name: "Handed to Orin" });
    await expect(card).toContainText("Waiting on you");
    await expect(card).toContainText("Done when: three links");
    await page.screenshot({ path: testInfo.outputPath("threads-handoff-waiting.png") });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(card).toContainText("Done", { timeout: 30_000 });
    await expect(card).toContainText("Orin's sources: a, b and c.");
    await idle(page);

    // A bot talks to another: a bot-to-bot channel the user can read.
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script([{ calls: [{ name: "talk_to_bot", arguments: { bot: "Orin", text: "@Orin can you check the copy?" } }] }, { text: "Asked Orin." }, { text: "Copy looks good." }]);
    await input.fill("Ask Orin to check the copy");
    await input.press("Enter");
    const approve = page.getByRole("region", { name: "Tool approval" });
    await expect.poll(async () => (await approve.count()) > 0 || await page.getByText("Asked Orin.").count() > 0, { timeout: 30_000 }).toBe(true);
    if (await approve.count()) await approve.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(sidebar.getByRole("button", { name: /^Nova and Orin(,.*)?$/ })).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await sidebar.getByRole("button", { name: /^Nova and Orin(,.*)?$/ }).click();
    await expect(page.getByText("Nova and Orin are talking")).toBeVisible();
    await expect(input).toHaveAttribute("placeholder", "Reply here to continue the bot-to-bot conversation");
    await expect(page.getByRole("button", { name: "Finish together" })).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("threads-dm.png") });
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
