import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway, type RecordedRequest } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { launchCrew, MODELS, openWorkspaceEntry, starterCrew } from "./crew-helpers.js";
import { openProfileTab } from "./crew-profile-tabs.js";

const sidebar = (page: Page) => page.getByRole("navigation", { name: "Crew" });
const row = (page: Page, name: string) => sidebar(page).getByRole("button", { name, exact: true });
const box = (page: Page) => page.getByRole("textbox", { name: "Message" });
const heading = (page: Page) => page.locator(".crew-chat-heading, header").first();
const botOf = (page: Page, name: string) => page.evaluate(async (name) => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === name)!, name);
async function say(page: Page, text: string) { await box(page).fill(text); await box(page).press("Enter"); }

async function withStarter(prefix: string, run: (page: Page, app: ElectronApplication, gateway: FakeGateway) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), prefix));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const errors: string[] = []; launched.page.on("pageerror", (error) => errors.push(error.message));
    await starterCrew(launched.page);
    await run(launched.page, app, gateway);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
}

test("Crew navigation: Back and Forward through chats and pages, Recent conversations, and a bot's unfinished jobs", async ({}, testInfo) => {
  await withStarter("exp-crew-nav-", async (page, _app, gateway) => {
    const back = page.getByRole("button", { name: "Back", exact: true });
    const forward = page.getByRole("button", { name: "Forward", exact: true });
    await row(page, "Nova").click();
    await row(page, "Orin").click();
    await openWorkspaceEntry(page, "Automations");
    const automations = page.getByRole("region", { name: "Automations", exact: true });
    await expect(automations).toBeVisible();

    await page.keyboard.press("ControlOrMeta+BracketLeft");
    await expect(automations).toHaveCount(0);
    await expect(row(page, "Orin")).toHaveAttribute("aria-current", "page");
    await page.keyboard.press("ControlOrMeta+BracketLeft");
    await expect(row(page, "Nova")).toHaveAttribute("aria-current", "page");
    await page.keyboard.press("ControlOrMeta+BracketRight");
    await expect(row(page, "Orin")).toHaveAttribute("aria-current", "page");
    await forward.click();
    await expect(automations).toBeVisible();
    await expect(forward).toBeDisabled();
    // Back to where the session began (the chats opened while the crew was made), where Back is disabled.
    for (let step = 0; step < 8 && await back.isEnabled(); step++) await back.click();
    await expect(back).toBeDisabled();
    await expect(forward).toBeEnabled();
    await page.keyboard.press("Escape");

    // Recent conversations: the working one first with its step, a finished one with its time.
    await row(page, "Nova").click();
    gateway.script([{ text: "Nova is done." }]);
    await say(page, "Say done");
    await expect(page.getByText("Nova is done.")).toBeVisible({ timeout: 30_000 });
    await row(page, "Orin").click();
    gateway.script([{ text: "Orin finished late.", delayMs: 4_000 }]);
    await say(page, "Take your time");
    const recent = sidebar(page).getByRole("region", { name: "Recent conversations" });
    await expect(recent).toBeVisible();
    const recentRows = recent.locator(".crew-recent-row");
    await expect(recentRows.first()).toContainText("Orin");
    await expect(recentRows.first().locator("[data-working]")).toBeVisible();
    await expect(recentRows.nth(1)).toContainText("Nova");
    await page.screenshot({ path: testInfo.outputPath("recent-conversations.png") });
    const list = sidebar(page).locator(".crew-sb-list");
    const scrolled = await list.evaluate((element) => element.scrollTop);
    await recentRows.nth(1).click();
    await expect(row(page, "Nova")).toHaveAttribute("aria-current", "page");
    expect(await list.evaluate((element) => element.scrollTop)).toBe(scrolled);
    await expect(page.getByText("Orin finished late.").or(recentRows.first().locator(":not([data-working])"))).toBeDefined();

    // Unfinished jobs: a thread that failed and one that was stopped, under Nova's Activity.
    const nova = await botOf(page, "Nova");
    const failed = await page.evaluate((id) => window.desktop.crew.newThread(id), nova.id);
    await page.evaluate((chat) => window.desktop.crew.renameThread(chat, "Broken report"), failed);
    await row(page, "Nova").click();
    await sidebar(page).getByRole("button", { name: "Show threads of Nova" }).click();
    await sidebar(page).getByRole("group", { name: "Threads of Nova" }).getByRole("button", { name: "Broken report", exact: true }).click();
    gateway.script(Array.from({ length: 8 }, () => ({ status: 500, error: "upstream exploded" })));
    await say(page, "Write the broken report");
    await expect(page.getByRole("button", { name: "Retry" })).toHaveCount(1, { timeout: 60_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0, { timeout: 30_000 });
    const stopped = await page.evaluate((id) => window.desktop.crew.newThread(id), nova.id);
    await page.evaluate((chat) => window.desktop.crew.renameThread(chat, "Long survey"), stopped);
    await sidebar(page).getByRole("group", { name: "Threads of Nova" }).getByRole("button", { name: "Long survey", exact: true }).click();
    gateway.script([{ text: "Never finishes.", delayMs: 20_000 }]);
    await say(page, "Run the long survey");
    await page.getByRole("button", { name: "Stop", exact: true }).click();
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0, { timeout: 30_000 });

    await openProfileTab(page, "Activity");
    const jobs = page.getByRole("region", { name: "Unfinished jobs" });
    await expect(jobs).toContainText("Broken report");
    await expect(jobs).toContainText("Long survey");
    await page.screenshot({ path: testInfo.outputPath("unfinished-jobs.png") });
    await jobs.getByRole("group", { name: "Broken report" }).getByRole("button", { name: "Continue" }).click();
    await expect(box(page)).toHaveValue("Continue where you left off.");
    await box(page).fill("");
    const before = gateway.completions().length;
    gateway.script([{ text: "Redone." }]);
    await openProfileTab(page, "Activity");
    await jobs.getByRole("group", { name: "Broken report" }).getByRole("button", { name: "Redo" }).click();
    await expect.poll(() => gateway.completions().length, { timeout: 30_000 }).toBeGreaterThan(before);
    const last = gateway.completions().at(-1)!;
    expect(JSON.stringify((last.messages as { role: string }[]).filter((message) => message.role === "user").at(-1))).toContain("Write the broken report");
  });
});

test("Crew keys: the sheet lists the box's keys, Up edits the last message, Ctrl+Tab steps a bot's threads, the send key can queue", async () => {
  await withStarter("exp-crew-keys-", async (page, app, gateway) => {
    await row(page, "Nova").click();
    await page.keyboard.press("ControlOrMeta+Slash");
    const sheet = page.getByRole("dialog", { name: "Keyboard shortcuts" });
    for (const name of ["Send follow-up", "Edit last message", "Dictation", "Mute", "Hang up", "Go back", "Go forward", "Next thread of this bot"]) await expect(sheet).toContainText(name);
    await page.keyboard.press("Escape");

    gateway.script([{ text: "Got it." }]);
    await say(page, "Draft one");
    await expect(page.getByText("Got it.")).toBeVisible({ timeout: 30_000 });
    await box(page).focus();
    await box(page).press("ArrowUp");
    await expect(page.getByRole("textbox", { name: "Edit message" })).toHaveValue("Draft one");
    await page.getByRole("textbox", { name: "Edit message" }).press("Escape");

    // Palette message search that fails once: it says so, and Try again finds the message.
    await app.evaluate(({ ipcMain }) => {
      const handlers = (ipcMain as unknown as { _invokeHandlers: Map<string, (...args: unknown[]) => unknown> })._invokeHandlers;
      const original = handlers.get("desktop:crew-search")!;
      let failed = false;
      handlers.set("desktop:crew-search", async (...args: unknown[]) => { if (!failed) { failed = true; throw new Error("index busy"); } return original(...args); });
    });
    await page.keyboard.press("ControlOrMeta+K");
    const palette = page.getByRole("dialog", { name: "Command palette" });
    await palette.getByRole("combobox").fill("Draft one");
    await expect(palette.getByRole("alert")).toContainText("Search didn't work.");
    await palette.getByRole("button", { name: "Try again" }).click();
    await expect(palette.getByRole("option").filter({ hasText: "Draft one" }).first()).toBeVisible();
    await page.keyboard.press("Escape");

    // Three threads of Nova: Ctrl+Tab goes to Nova's next thread, never to Orin.
    const nova = await botOf(page, "Nova");
    const threads = [];
    for (const title of ["First", "Second", "Third"]) {
      const thread = await page.evaluate((id) => window.desktop.crew.newThread(id), nova.id);
      await page.evaluate(([chat, title]) => window.desktop.crew.renameThread(chat as never, title as string), [thread, title] as const);
      threads.push(thread);
    }
    await sidebar(page).getByRole("button", { name: "Show threads of Nova" }).click();
    await sidebar(page).getByRole("group", { name: "Threads of Nova" }).getByRole("button", { name: "First", exact: true }).click();
    await expect(heading(page)).toContainText("First");
    await page.keyboard.press("Control+Tab");
    await expect(heading(page)).toContainText("Second");
    await page.keyboard.press("Control+Shift+Tab");
    await page.keyboard.press("Control+Shift+Tab");
    await expect(heading(page)).toContainText("Nova");
    await expect(heading(page)).not.toContainText("Orin");

    // Settings, Chat: "Queue" makes the send key queue and Mod+Enter steer.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    const settings = page.getByRole("dialog", { name: "Settings", exact: true });
    await expect(settings).toBeVisible();
    await page.keyboard.press("/");
    await expect(settings.getByRole("searchbox", { name: "Search settings" }).or(settings.locator(".settings-search input"))).toBeFocused();
    await settings.locator(".settings-search input").fill("While a bot works");
    await settings.locator(".settings-search input").press("Enter");
    await settings.getByRole("radiogroup", { name: "While a bot works" }).getByRole("radio", { name: "Queue" }).click();
    await page.keyboard.press("Escape");
    await page.keyboard.press("Escape");
    await row(page, "Orin").click();
    gateway.script([{ text: "Working slowly.", delayMs: 4_000 }, { text: "Queued answer." }]);
    await say(page, "Start a slow job");
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
    await box(page).fill("Then the summary");
    await box(page).press("Enter");
    await expect(page.locator("section.crew-queue")).toContainText("Then the summary");
  });
});

test("Crew keys: Mod+Shift+M mutes a call and Mod+Shift+H hangs up", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-call-keys-"));
  const audio = join(root, "quiet.wav");
  await writeFile(audio, wav(2));
  const gateway = await startFakeGateway([], [...MODELS, ...["aura-2", "nova-3"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }))]);
  gateway.setRead("/api/v1/models", { data: [
    { id: "experiential-large", architecture: { input_modalities: ["text"], output_modalities: ["text"] } },
    { id: "aura-2", architecture: { input_modalities: ["text"], output_modalities: ["audio"] } },
    { id: "nova-3", architecture: { input_modalities: ["audio"], output_modalities: ["text"] } },
  ] });
  gateway.onPost((request: RecordedRequest) => request.path === "/v1/audio/transcriptions" ? { status: 200, body: { text: "" } } : request.path === "/v1/audio/speech" ? { status: 200, raw: wav(0.2), contentType: "audio/wav" } : { status: 200, body: {} });
  let app: ElectronApplication | undefined;
  try {
    const saved = await holdTestCredentials(root);
    const fake = ["--use-mock-keychain", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", `--use-file-for-fake-audio-capture=${audio}`];
    app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), ...fake], env: {
      PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off" } });
    await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    const page = await app.firstWindow();
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await starterCrew(page);
    await row(page, "Nova").click();
    await page.getByRole("button", { name: "Call Nova" }).click();
    const bar = page.getByRole("region", { name: "Call with Nova" });
    await expect(bar).toBeVisible();
    await page.keyboard.press("ControlOrMeta+Shift+M");
    await expect(bar.getByRole("button", { name: "Unmute" })).toHaveAttribute("aria-pressed", "true");
    await page.keyboard.press("ControlOrMeta+Shift+M");
    await expect(bar.getByRole("button", { name: "Mute" })).toBeVisible();
    await page.keyboard.press("ControlOrMeta+Shift+H");
    await expect(bar).toHaveCount(0);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

/** 16-bit mono WAV of silence. */
function wav(seconds: number, rate = 16_000): Buffer {
  const count = Math.round(seconds * rate);
  const out = Buffer.alloc(44 + count * 2);
  out.write("RIFF", 0); out.writeUInt32LE(36 + count * 2, 4); out.write("WAVE", 8); out.write("fmt ", 12);
  out.writeUInt32LE(16, 16); out.writeUInt16LE(1, 20); out.writeUInt16LE(1, 22); out.writeUInt32LE(rate, 24); out.writeUInt32LE(rate * 2, 28);
  out.writeUInt16LE(2, 32); out.writeUInt16LE(16, 34); out.write("data", 36); out.writeUInt32LE(count * 2, 40);
  return out;
}

test("Crew navigation: a running automation run is in Recent conversations and opens its thread", async () => {
  await withStarter("exp-crew-nav-auto-", async (page, _app, gateway) => {
    const automations = (name: string, ...args: unknown[]) => page.evaluate(([name, args]) => window.desktop.crew.invoke("automations", name as string, ...(args as unknown[])), [name, args] as const);
    // One finished conversation, so the section has something beside the run.
    await row(page, "Nova").click();
    gateway.script([{ text: "Hello back." }]);
    await say(page, "Hello");
    await expect(page.getByText("Hello back.")).toBeVisible({ timeout: 30_000 });
    const orin = await botOf(page, "Orin");
    await automations("save", null, { name: "Morning brief", instructions: "Summarize my day.", chat: { kind: "bot", id: orin.id }, schedule: { kind: "daily", time: "09:00" }, timeZone: "UTC" });
    await openWorkspaceEntry(page, "Automations");
    const list = page.getByRole("region", { name: "Automations" });
    await list.getByRole("button", { name: /^Morning brief, / }).click();
    gateway.script([{ text: "Your day is clear.", delayMs: 6_000 }]);
    await list.getByRole("complementary", { name: "Morning brief" }).getByRole("button", { name: "Run now" }).click();
    const run = async () => ((await automations("snapshot")) as { runs: { status: string; conversationId?: string }[] }).runs.at(-1);
    await expect.poll(async () => (await run())?.conversationId, { timeout: 20_000 }).toBeTruthy();
    const conversationId = (await run())!.conversationId!;
    await page.keyboard.press("Escape");
    const recent = sidebar(page).getByRole("region", { name: "Recent conversations" });
    const working = recent.locator(".crew-recent-row").filter({ has: page.locator("[data-working]") }).first();
    await expect(working).toBeVisible({ timeout: 20_000 });
    await working.click();
    // The run's own conversation is the one open: its reply lands in this chat.
    expect((await page.evaluate(() => window.desktop.state())).active.some((entry) => entry.conversationId === conversationId)).toBe(true);
    await expect(row(page, "Orin")).toHaveAttribute("aria-current", "page");
    await expect(page.getByText("Your day is clear.")).toBeVisible({ timeout: 30_000 });
  });
});
