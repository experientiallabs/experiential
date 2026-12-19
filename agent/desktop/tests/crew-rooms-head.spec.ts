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

const idle = async (page: Page) => expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 30_000 }).toBe(0);

test("Crew channel header: pinned message, find, export, long messages and usage, in a channel and a thread", async ({}, testInfo) => {
  test.setTimeout(180_000);
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-rooms-head-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway);
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    const input = page.getByRole("textbox", { name: "Message" });

    // A long line folds; find shows it in full while searching.
    const long = `${"The launch plan covers every page we ship. ".repeat(18)}The last word is zephyr.`;
    gateway.script([{ text: "Main answer about the plan.", cost: 0.02 }]);
    await input.fill(long);
    await input.press("Enter");
    await expect(page.getByText("Main answer about the plan.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    const bubble = page.locator(".crew-msg-user .crew-bubble").first();
    await expect(bubble).toHaveAttribute("data-clipped", "");
    await expect(page.getByRole("button", { name: "Show full message" })).toBeVisible();
    // Find is Cmd/Ctrl+F (and the chat menu): the header keeps only faces, Threads and the panel toggle.
    await expect(page.getByRole("button", { name: "Find in conversation" })).toHaveCount(0);
    await page.keyboard.press("ControlOrMeta+F");
    const bar = page.getByRole("search", { name: "Find in this conversation" });
    await expect(bar).toBeVisible();
    await bar.getByRole("textbox").fill("zephyr");
    await expect(page.locator(".crew-chat-column[data-finding]")).toHaveCount(1);
    expect(await bubble.evaluate((element) => element.scrollHeight <= element.clientHeight + 1)).toBe(true);
    await bar.getByRole("textbox").press("Escape");
    await expect(bar).toHaveCount(0);

    // Pin the reply: the header's pinned menu shows it, jumps to it and unpins it.
    const reply = page.locator(".crew-msg[data-message$=':bot']").first();
    await reply.hover();
    await reply.getByRole("button", { name: "More actions" }).click();
    await page.getByRole("menuitem", { name: "Pin message" }).click();
    const pinned = page.getByRole("button", { name: "Pinned message" });
    await expect(pinned).toBeVisible();
    await pinned.click();
    const pinMenu = page.getByRole("menu", { name: "Pinned message" });
    await expect(pinMenu).toContainText("Main answer about the plan.");
    await page.screenshot({ path: testInfo.outputPath("rooms-head-pinned-light.png") });
    await pinMenu.getByRole("menuitem", { name: "Unpin" }).click();
    await expect(pinned).toHaveCount(0);

    // A thread from the feed: the header now acts on it. Find, pin and export reach the thread panel.
    await page.getByRole("button", { name: "Threads", exact: true }).click();
    gateway.script([{ text: "Thread reply about pricing.", cost: 0.03 }]);
    const start = page.getByRole("textbox", { name: "Start a thread" });
    await start.fill("Price the launch");
    await start.press("Enter");
    const panel = page.getByRole("region", { name: /^Thread: / });
    await expect(panel.getByText("Thread reply about pricing.")).toBeVisible({ timeout: 30_000 });
    await idle(page);
    await page.keyboard.press("ControlOrMeta+F");
    const threadFind = panel.getByRole("search", { name: "Find in this conversation" });
    await expect(threadFind).toBeVisible();
    await threadFind.getByRole("textbox").press("Escape");
    await expect(threadFind).toHaveCount(0);
    const threadReply = panel.locator(".crew-msg[data-message$=':bot']").first();
    await threadReply.hover();
    await threadReply.getByRole("button", { name: "More actions" }).click();
    await page.getByRole("menuitem", { name: "Pin message" }).click();
    await expect(pinned).toBeVisible();
    await pinned.click();
    await expect(page.getByRole("menu", { name: "Pinned message" })).toContainText("Thread reply about pricing.");
    await page.keyboard.press("Escape");
    // Copy as Markdown copies the thread, not the channel's main conversation.
    await page.getByRole("button", { name: "Launch team menu" }).click();
    await page.getByRole("menuitem", { name: "Copy as Markdown" }).click();
    await expect.poll(() => app!.evaluate(({ clipboard }) => clipboard.readText())).toContain("Thread reply about pricing.");
    expect(await app.evaluate(({ clipboard }) => clipboard.readText())).not.toContain("Main answer about the plan.");

    // The usage chip counts every member's runs in the channel and its threads: 2 + 3 credits.
    const chip = page.getByRole("button", { name: /^Credits in this channel and its threads:/ });
    await expect(chip).toHaveAccessibleName(/5 in total$/);
    await chip.focus();
    await expect(page.getByRole("tooltip")).toContainText("Every member's runs in this channel and its threads");
    await page.screenshot({ path: testInfo.outputPath("rooms-head-thread-light.png") });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("rooms-head-thread-dark.png") });
    await page.emulateMedia({ colorScheme: "light" });
    await chip.blur();
    await page.setViewportSize({ width: 780, height: 900 });
    await page.screenshot({ path: testInfo.outputPath("rooms-head-780.png") });
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
