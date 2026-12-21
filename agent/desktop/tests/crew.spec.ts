import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { newFromMenu } from "./crew-helpers.js";
import { openBotSettings, openProfileTab } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
type Message = { role: string; content: unknown };
const messagesOf = (body: Record<string, unknown>) => body.messages as Message[];
const systemOf = (body: Record<string, unknown>) => {
  const content = messagesOf(body)[0]?.content;
  return typeof content === "string" ? content : JSON.stringify(content);
};

async function launchCrew(root: string, gateway: FakeGateway, ready: (page: Page) => Promise<void>): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off", EXP_CODE_DESKTOP_NOTIFICATIONS: "record" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await ready(page);
  return { app, page };
}

test("Crew: a starter crew, a direct message with one bot, and a channel that delegates to a teammate", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    expect(await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.getTitle())).toBe("Exp Desktop Crew");
    await page.screenshot({ path: testInfo.outputPath("crew-empty-light.png") });

    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    for (const name of ["Nova", "Orin", "Wren", "Launch team"]) await expect(sidebar.getByRole("button", { name, exact: true })).toBeVisible();
    await expect(page.getByRole("heading", { name: "Launch team is ready" })).toBeVisible();
    // Orin runs on another model than its lead, as a bot's own model is part of its profile.
    await page.evaluate(async () => {
      const orin = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Orin")!;
      await window.desktop.crew.saveBot(orin.id, { name: orin.name, role: orin.role, personality: orin.personality, model: "experiential-small", color: orin.color });
    });

    // A direct message: Nova answers in its own voice, on its own model, and asks before writing a file.
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    await expect(page.getByRole("heading", { name: "Say hi to Nova" })).toBeVisible();
    // What it does heads its settings list.
    await openBotSettings(page);
    await expect(page.locator("aside.crew-settings .crew-settings-intro")).toContainText("You write, run and fix code.");
    gateway.script([
      { calls: [{ name: "write", arguments: { path: "hello.md", content: "# Hello from Nova\n" } }] },
      { text: "Hi! I'm **Nova**. I wrote hello.md for you." },
    ]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Introduce yourself and write a hello file");
    await input.press("Enter");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review.getByRole("heading", { name: "Write a file", exact: true })).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("I wrote hello.md for you.", { exact: false })).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    const direct = gateway.completions().at(-1)!;
    expect(direct.model).toBe("experiential-large");
    expect(systemOf(direct)).toContain("You are Nova, Engineer.");
    expect(systemOf(direct)).toContain("You write, run and fix code.");
    await openProfileTab(page, "Files");
    // The file also shows under "Changed in this chat"; the folder list is the last of the two.
    await expect(page.getByRole("tabpanel").locator(".files-lib-row").filter({ hasText: "hello.md" }).last()).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("crew-direct-light.png") });

    // A team chat: the lead hands research to Orin, who runs on its own model and instructions.
    await sidebar.getByRole("button", { name: "Launch team", exact: true }).click();
    const before = gateway.completions().length;
    gateway.script([
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Find three facts about the launch market.", agent: "orin" }] } }] },
      { text: "Orin's findings: the market is growing." },
      { text: "Orin looked into it: **the market is growing.** I'll draft the plan next." },
    ]);
    await input.fill("Research the market for our launch");
    await input.press("Enter");
    // Delegating runs teammates with this chat's tools, so the lead asks first, like any other tool.
    await expect(review).toBeVisible({ timeout: 30_000 });
    await expect(review.getByRole("heading", { name: "Hand tasks to teammates", exact: true })).toBeVisible();
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    const handoff = page.getByRole("region", { name: "Handed to Orin" });
    await expect(handoff).toContainText("Find three facts about the launch market.", { timeout: 30_000 });
    await expect(handoff).toContainText("Orin's findings: the market is growing.", { timeout: 30_000 });
    await expect(handoff).toContainText(/done/i);
    await expect(page.getByText("I'll draft the plan next.", { exact: false })).toBeVisible({ timeout: 30_000 });
    const [lead, teammate] = gateway.completions().slice(before);
    expect(lead!.model).toBe("experiential-large");
    expect(systemOf(lead!)).toContain('You lead the channel "Launch team"');
    expect(systemOf(lead!)).toContain("- orin: Orin, Researcher (model experiential-small)");
    expect(JSON.stringify(lead!.tools)).toContain("orin (host, model experiential-small)");
    expect(teammate!.model).toBe("experiential-small");
    expect(systemOf(teammate!)).toContain("You are Orin, Researcher.");
    expect(JSON.stringify(messagesOf(teammate!).at(-1))).toContain("Find three facts about the launch market.");
    for (const request of gateway.requests.filter((entry) => entry.path === "/v1/chat/completions")) expect(request.headers.authorization).toBe("Bearer xpl_crew_test_only");
    await page.screenshot({ path: testInfo.outputPath("crew-team-light.png") });

    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: testInfo.outputPath("crew-team-dark.png") });
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    await page.screenshot({ path: testInfo.outputPath("crew-direct-dark.png") });
    await newFromMenu(page, "New channel");
    await expect(page.getByRole("dialog", { name: "New channel" })).toBeVisible();
    await page.screenshot({ path: testInfo.outputPath("crew-new-channel-dark.png") });
    await page.keyboard.press("Escape");
    await page.emulateMedia({ colorScheme: "light" });
    expect(errors).toEqual([]);

    // The roster and both conversations survive a restart.
    await app.close(); app = undefined;
    const reopened = await launchCrew(root, gateway, (next) => expect(next.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Launch team", exact: true })).toBeVisible());
    app = reopened.app;
    await expect(reopened.page.getByRole("region", { name: "Handed to Orin" })).toContainText("Orin's findings");
    await reopened.page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
    await expect(reopened.page.getByText("I wrote hello.md for you.", { exact: false })).toBeVisible();
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew: two bots work at the same time, each waiting on its own approval", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await expect(sidebar.getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
    const write = { calls: [{ name: "write", arguments: { path: "notes.md", content: "# Notes\n" } }] };
    gateway.script([write, write, { text: "Saved notes.md." }, { text: "Saved notes.md." }]);
    const input = page.getByRole("textbox", { name: "Message" });
    const review = page.getByRole("region", { name: "Tool approval" });

    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    await input.fill("Write notes");
    await input.press("Enter");
    await expect(sidebar.getByRole("button", { name: "Nova, waiting for your approval" })).toBeVisible({ timeout: 30_000 });
    // While Nova waits, Orin starts on its own message.
    await sidebar.getByRole("button", { name: "Orin", exact: true }).click();
    await input.fill("Write notes too");
    await input.press("Enter");
    await expect(sidebar.getByRole("button", { name: "Orin, waiting for your approval" })).toBeVisible({ timeout: 30_000 });
    await expect(review.getByRole("heading", { name: "Write a file", exact: true })).toBeVisible();
    expect(await page.evaluate(async () => (await window.desktop.state()).active.length)).toBe(2);
    expect(await page.evaluate(async () => (await window.desktop.toolReviews()).length)).toBe(2);
    // The other bot's request is shown in its own sidebar row, not as a line above this chat's composer.
    await expect(sidebar.getByRole("button", { name: "Nova, waiting for your approval" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Nova is waiting for your approval" })).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("crew-two-approvals-light.png") });

    // Orin's approval answers only Orin; Nova keeps waiting.
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("Saved notes.md.", { exact: false })).toBeVisible({ timeout: 30_000 });
    await expect(sidebar.getByRole("button", { name: "Nova, waiting for your approval" })).toBeVisible();
    await sidebar.getByRole("button", { name: "Nova, waiting for your approval" }).click();
    await expect(page.getByRole("heading", { name: "Say hi to Nova" })).toHaveCount(0);
    await expect(review.getByRole("heading", { name: "Write a file", exact: true })).toBeVisible();
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("Saved notes.md.", { exact: false })).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    await expect(sidebar.getByRole("button", { name: "Nova", exact: true })).toBeVisible();
    expect(await page.evaluate(async () => (await window.desktop.state()).active)).toEqual([]);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
