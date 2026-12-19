import { _electron as electron, expect, test, type ElectronApplication, type Locator, type Page } from "@playwright/test";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import type { AutomationsSnapshot } from "../src/main/crew/automations/types.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

/** Automations in the chat: task bubbles (C-080/081), note rows (C-086), goals (C-147), holds (A-1124), app accounts (A-1082). */
const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const STDIO_SERVER = resolve("tests/fixtures/stdio-mcp-server.mjs");

async function launch(root: string, gateway: FakeGateway): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off", EXP_CODE_CREW_TEST_CLOCK: "1", TZ: "UTC" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}
const invoke = <T>(page: Page, name: string, ...args: unknown[]) =>
  page.evaluate(([name, args]) => window.desktop.crew.invoke("automations", name as string, ...(args as unknown[])), [name, args] as const) as Promise<T>;
const snapshot = (page: Page) => invoke<AutomationsSnapshot>(page, "snapshot");
async function makeBot(page: Page, name: string): Promise<{ id: string }> {
  const bot = await page.evaluate((name) => window.desktop.crew.saveBot(null, { name, role: "Assistant", personality: "You help.", model: "experiential-large", color: "blue" }), name);
  await page.reload();
  await expect(page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name, exact: true })).toBeVisible();
  return bot;
}
async function openChat(page: Page, name: string) { await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name, exact: true }).click(); }

/** Light and dark, full width and the 780px minimum, into PARITY_SHOTS when set. */
async function shots(app: ElectronApplication, page: Page, name: string, target?: Locator) {
  const folder = process.env.PARITY_SHOTS;
  if (!folder) return;
  await mkdir(folder, { recursive: true });
  for (const width of [1220, 780]) {
    await app.evaluate(({ BrowserWindow }, size) => BrowserWindow.getAllWindows()[0]!.setSize(size, 860), width);
    for (const scheme of ["light", "dark"] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      await target?.scrollIntoViewIfNeeded();
      await page.screenshot({ path: join(folder, `${name}-${scheme}${width === 780 ? "-780" : ""}.png`) });
    }
  }
  await page.emulateMedia({ colorScheme: "light" });
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1220, 860));
}

async function withApp(work: (app: ElectronApplication, page: Page, gateway: FakeGateway, root: string) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-auto-chat-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway); app = launched.app;
    const errors: string[] = []; launched.page.on("pageerror", (error) => errors.push(error.message));
    await work(app, launched.page, gateway, root);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
}

test("Crew automations in chat: a webhook run reads as a webhook task with its event payload; a routine names itself", async () => {
  await withApp(async (app, page, gateway) => {
    const nova = await makeBot(page, "Nova");
    const hook = await invoke<{ id: string; webhook: { token: string } }>(page, "save", null, { kind: "webhook", name: "Deploys", instructions: "Summarize the deploy.", chat: { kind: "bot", id: nova.id } });
    const { webhookBase } = await snapshot(page);
    const secret = await invoke<string>(page, "secret", hook.id);
    gateway.script([{ text: "Deploy 42 went out." }]);
    const answer = await fetch(`${webhookBase}/hooks/${hook.webhook.token}`, { method: "POST", headers: { authorization: `Bearer ${secret}`, "content-type": "application/json" }, body: JSON.stringify({ type: "deploy", build: 42 }) });
    expect(answer.status).toBe(202);
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    await openChat(page, "Nova");
    const task = page.getByRole("region", { name: "Webhook task" });
    await expect(task).toContainText("Summarize the deploy.");
    await expect(task).toContainText("Deploys");
    await task.getByRole("button", { name: "View event payload" }).click();
    await expect(task.getByLabel("Event payload")).toContainText("\"build\": 42");
    await shots(app, page, "C-080-webhook-task", task);
    await task.getByRole("button", { name: "Hide event payload" }).click();
    await expect(task.getByLabel("Event payload")).toHaveCount(0);

    const daily = await invoke<{ id: string }>(page, "save", null, { name: "Morning brief", instructions: "Summarize my day.", chat: { kind: "bot", id: nova.id }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" });
    gateway.script([{ text: "Your day is clear." }]);
    await invoke(page, "runNow", daily.id);
    const routine = page.getByRole("region", { name: "Routine · Morning brief" });
    await expect(routine).toContainText("Summarize my day.", { timeout: 30_000 });
    await expect(routine.getByRole("button", { name: "View event payload" })).toHaveCount(0);
    await routine.getByRole("button", { name: "Show the full request" }).click();
    await expect(routine).toContainText("Nobody is watching this run.");
    await shots(app, page, "C-081-routine-task", routine);
  });
});

test("Crew automations in chat: a wait's follow-up turn shows a note row with its instructions on demand", async () => {
  await withApp(async (app, page, gateway, root) => {
    await makeBot(page, "Nova");
    await openChat(page, "Nova");
    const file = join(root, "report-ready.txt");
    gateway.script([
      { calls: [{ name: "wait_until", arguments: { label: "the report file appears", kind: "file", path: file, follow_up: "Read the report and summarize it." } }] },
      { text: "I'll tell you when the report is there." },
    ]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("tell me when the report is ready"); await input.press("Enter");
    await expect(page.getByText("I'll tell you when the report is there.")).toBeVisible({ timeout: 30_000 });
    gateway.script([{ text: "The report is ready: three items." }]);
    await writeFile(file, "done");
    await invoke(page, "testAdvanceClock", 60_000);
    await expect(page.getByText("The report is ready: three items.")).toBeVisible({ timeout: 30_000 });
    const note = page.getByRole("note", { name: "Automation note" });
    await expect(note).toContainText("Following up on the wait: the report file appears");
    await note.getByRole("button", { name: "Show instructions" }).click();
    await expect(note).toContainText("Read the report and summarize it.");
    await shots(app, page, "C-086-note-row", note);
    await note.getByRole("button", { name: "Hide instructions" }).click();
    await expect(note).not.toContainText("Read the report and summarize it.");
  });
});

test("Crew automations in chat: Work until done and /goal start one goal; the Goals panel jumps, dismisses and restores", async () => {
  await withApp(async (app, page, gateway) => {
    await makeBot(page, "Nova");
    await openChat(page, "Nova");
    // Work until done from the message box: a real goal that finishes when the bot says so.
    gateway.script([{ calls: [{ name: "goal_done", arguments: { summary: "Notes tidied." } }] }, { text: "All tidy." }]);
    await page.getByRole("button", { name: "Add", exact: true }).click();
    await page.getByRole("menuitemcheckbox", { name: /Work until done/ }).click();
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Tidy the notes folder"); await input.press("Enter");
    await expect.poll(async () => (await snapshot(page)).goals[0]?.status, { timeout: 30_000 }).toBe("done");
    expect((await snapshot(page)).goals[0]).toMatchObject({ goal: "Tidy the notes folder", progress: "Notes tidied." });
    expect(JSON.stringify(gateway.completions()[0]!.tools)).toContain("goal_done");
    await expect(page.getByRole("region", { name: "Work until done" })).toContainText("Tidy the notes folder");

    // /goal does the same.
    gateway.script([{ calls: [{ name: "goal_done", arguments: { summary: "Haiku written." } }] }, { text: "Done." }]);
    await input.fill("/goal Write a haiku"); await input.press("Enter");
    await expect.poll(async () => (await snapshot(page)).goals.length, { timeout: 30_000 }).toBe(2);
    await expect.poll(async () => (await snapshot(page)).goals.every((goal) => goal.status === "done"), { timeout: 30_000 }).toBe(true);

    await page.getByRole("button", { name: "Goals" }).click();
    const panel = page.getByRole("dialog", { name: "Goals" });
    await expect(panel.getByRole("listitem")).toHaveCount(2);
    const first = panel.getByRole("listitem", { name: "Tidy the notes folder" });
    await expect(first).toContainText("Done");
    await expect(first).toContainText(/Started /);
    await expect(first).toContainText(/Ended /);
    await shots(app, page, "C-147-goals-panel", panel);
    await first.getByRole("button", { name: "Dismiss" }).click();
    await expect(panel.getByRole("listitem")).toHaveCount(1);
    await panel.getByRole("button", { name: "Dismissed (1)" }).click();
    await panel.getByRole("listitem", { name: "Tidy the notes folder" }).getByRole("button", { name: "Restore" }).click();
    await expect.poll(async () => (await snapshot(page)).goals.some((goal) => goal.dismissed)).toBe(false);
    await panel.getByRole("button", { name: "Back to goals" }).click();
    await panel.getByRole("listitem", { name: "Tidy the notes folder" }).getByRole("button", { name: "Jump to message" }).click();
    await expect(panel).toHaveCount(0);
    await expect(page.getByRole("region", { name: "Work until done" }).filter({ hasText: "Tidy the notes folder" })).toBeInViewport();
  });
});

test("Crew automations in chat: a routine due while its bot is over its daily cap is skipped and says why", async () => {
  await withApp(async (app, page, gateway) => {
    const nova = await makeBot(page, "Nova");
    await openChat(page, "Nova");
    await page.evaluate((id) => window.desktop.crew.invoke("shell", "setCap", id, { credits: 5, period: "day" }), nova.id);
    gateway.script([{ text: "That was expensive.", cost: 0.06 }]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Do the big job"); await input.press("Enter");
    await expect(page.getByText("That was expensive.")).toBeVisible({ timeout: 30_000 });
    const daily = await invoke<{ id: string }>(page, "save", null, { name: "Morning brief", instructions: "Summarize my day.", chat: { kind: "bot", id: nova.id }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" });
    const before = gateway.completions().length;
    await invoke(page, "runNow", daily.id);
    await invoke(page, "runNow", daily.id);
    const runs = (await snapshot(page)).runs.filter((run) => run.automationId === daily.id);
    expect(runs.map((run) => run.status)).toEqual(["skipped", "skipped"]);
    expect(runs[0]!.detail).toMatch(/^This bot's daily usage cap \(5 credits\) is reached\. Runs start again /);
    expect(gateway.completions()).toHaveLength(before);
    // Nothing was kept waiting behind the cap.
    expect(await page.evaluate(() => window.desktop.crew.invoke("shell", "status")).then((status) => (status as { held: unknown[] }).held)).toEqual([]);

    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: /^Automations/ }).click();
    const automations = page.getByRole("region", { name: "Automations" });
    await automations.getByRole("button", { name: /^Morning brief, / }).click();
    const panel = automations.getByRole("complementary", { name: "Morning brief" });
    await expect(panel.getByRole("region", { name: "Recent runs" }).getByRole("status")).toContainText("Skipped 2 runs: this bot's daily usage cap (5 credits) is reached.");
    await shots(app, page, "A-1124-cap-skips", panel);
    await automations.locator("header").getByRole("button", { name: "More" }).click();
    await page.getByRole("menuitem", { name: "Health" }).click();
    await expect(page.getByRole("dialog", { name: "Health" })).toContainText("Skipped 2 runs: this bot's daily usage cap (5 credits) is reached.");
  });
});

test("Crew automations in chat: an app-event routine names the connector account it checks and says when it is gone", async () => {
  await withApp(async (app, page) => {
    const nova = await makeBot(page, "Nova");
    await page.evaluate((command) => window.desktop.addCustomServer({ name: "Fixture", transport: "stdio", command: "node", args: [command] }, { enabled: true }), STDIO_SERVER);
    const fixture = () => page.evaluate(async () => (await window.desktop.connectors()).find((row) => row.name === "Fixture" && row.connectionId));
    await expect.poll(fixture, { timeout: 60_000 }).toBeTruthy();
    const connector = (await fixture())!;
    await page.evaluate(([bot, id]) => window.desktop.crew.setConnectors(bot!, [id!]), [nova.id, connector.id]);
    const sources = await invoke<{ connectorId: string; accounts: { label: string }[]; tools: { name: string }[] }[]>(page, "appSources", { kind: "bot", id: nova.id });
    expect(sources[0]).toMatchObject({ connectorId: connector.id, accounts: [{ label: expect.any(String) }] });
    const label = sources[0]!.accounts[0]!.label;
    const routine = await invoke<{ id: string }>(page, "save", null, { kind: "app", name: "Echo watch", instructions: "Say what changed.", chat: { kind: "bot", id: nova.id }, timeZone: "UTC",
      app: { connectorId: connector.id, tool: sources[0]!.tools.find((tool) => tool.name.endsWith("echo"))!.name, args: { text: "hi" }, connectionId: "gone-account", accountLabel: "Personal" } });

    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: /^Automations/ }).click();
    const automations = page.getByRole("region", { name: "Automations" });
    await automations.getByRole("button", { name: /^Echo watch, / }).click();
    await automations.getByRole("complementary", { name: "Echo watch" }).getByRole("button", { name: "Edit", exact: true }).click();
    const editor = page.getByRole("dialog", { name: "Edit Echo watch" });
    const account = editor.getByRole("button", { name: /^Account: / });
    await expect(account).toHaveAccessibleName("Account: Personal (not available)");
    await account.click();
    const choices = page.getByRole("menu", { name: "Account" });
    await expect(choices.getByRole("menuitemcheckbox")).toHaveText([`Automatic (${label})`, label, "Personal (not available)"]);
    await shots(app, page, "A-1082-account-choice", editor);
    await choices.getByRole("menuitemcheckbox", { name: `Automatic (${label})` }).click();
    await editor.getByRole("button", { name: "Save" }).click();
    await expect.poll(async () => (await snapshot(page)).automations.find((entry) => entry.id === routine.id)?.app?.connectionId).toBeUndefined();
  });
});
