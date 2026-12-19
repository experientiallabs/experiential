import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import type { AutomationsSnapshot } from "../src/main/crew/automations/types.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openWorkspaceEntry } from "./crew-helpers.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
type Message = { role: string; content: unknown };
const lastUserText = (body: Record<string, unknown>) => JSON.stringify((body.messages as Message[]).filter((message) => message.role === "user").at(-1)?.content ?? "");

async function launch(root: string, gateway: FakeGateway, offsetMs = 0): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off", EXP_CODE_CREW_TEST_CLOCK: "1", EXP_CODE_CREW_TEST_CLOCK_OFFSET_MS: String(offsetMs), TZ: "UTC" },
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
  // A bot saved outside the editor shows once the window rereads the roster.
  await page.reload();
  await expect(page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name, exact: true })).toBeVisible();
  return bot;
}

test("Crew automations: a reminder asked for in chat fires on time and posts its run in the bot's chat", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-auto-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway); app = launched.app; const page = launched.page;
    await makeBot(page, "Nova");
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    gateway.script([
      { calls: [{ name: "trigger", arguments: { action: "create", name: "Stretch", instructions: "Remind me to stretch.", schedule: { kind: "once", in_minutes: 2 } } }] },
      { text: "Done. I'll remind you in two minutes." },
    ]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("remind me in 2 minutes to stretch");
    await input.press("Enter");
    await expect(page.getByText("I'll remind you in two minutes.")).toBeVisible({ timeout: 30_000 });
    const request = gateway.completions().at(-2)!;
    expect(JSON.stringify(request.tools)).toContain("\"trigger\"");
    expect(JSON.stringify(request.messages)).toContain("You can act later on your own");
    // The card is titled by the automation's name; the line under it reads as the Automations list does.
    const card = page.getByLabel("Set up: Stretch");
    await expect(card.getByText("Stretch", { exact: true })).toBeVisible();
    await expect(card.getByText(/^Once (today|tomorrow) at .* · Nova$/)).toBeVisible();
    expect((await snapshot(page)).automations).toEqual([expect.objectContaining({ name: "Stretch", createdBy: "bot", enabled: true })]);

    gateway.script([{ text: "Time to stretch!" }]);
    await invoke(page, "testAdvanceClock", 2 * 60_000);
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    expect(lastUserText(gateway.completions().at(-1)!)).toContain("Automation \\\"Stretch\\\"");
    await expect(page.getByText("Time to stretch!")).toBeVisible();
    await expect(page.getByRole("region", { name: "Automation run" })).toContainText("Stretch");
    // The automation's request is a task bubble that names the routine, not a message from the user.
    await expect(page.getByRole("region", { name: "Routine · Stretch" })).toContainText("Remind me to stretch.");
    await expect(page.locator(".crew-msg-user .crew-bubble", { hasText: "Remind me to stretch." })).toHaveCount(0);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew automations: a loopback webhook starts a run with its payload and refuses a wrong secret", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-auto-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway); app = launched.app; const page = launched.page;
    const nova = await makeBot(page, "Nova");
    const automation = await invoke<{ id: string; webhook: { token: string } }>(page, "save", null, { kind: "webhook", name: "Deploys", instructions: "Summarize the deploy.", chat: { kind: "bot", id: nova.id } });
    const { webhookBase } = await snapshot(page);
    expect(webhookBase).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/);
    const url = `${webhookBase}/hooks/${automation.webhook.token}`;
    const secret = await invoke<string>(page, "secret", automation.id);
    const wrong = await fetch(url, { method: "POST", headers: { authorization: "Bearer wrong", "content-type": "application/json" }, body: "{}" });
    expect(wrong.status).toBe(401);
    gateway.script([{ text: "Deploy 42 went out." }]);
    const right = await fetch(url, { method: "POST", headers: { authorization: `Bearer ${secret}`, "content-type": "application/json" }, body: JSON.stringify({ type: "deploy", build: 42 }) });
    expect(right.status).toBe(202);
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    expect(lastUserText(gateway.completions().at(-1)!)).toContain("\\\"build\\\": 42");
    const calls = await invoke<{ outcome: string }[]>(page, "calls", automation.id);
    expect(calls.map((call) => call.outcome)).toEqual(["accepted", "bad-secret"]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew automations: page actions persist across a restart, and only the newest missed run catches up", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-auto-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let launched = await launch(root, gateway); app = launched.app; let page = launched.page;
    const nova = await makeBot(page, "Nova");
    const hourly = await invoke<{ id: string }>(page, "save", null, { name: "Hourly check", instructions: "Check the inbox.", chat: { kind: "bot", id: nova.id }, schedule: { kind: "cron", expression: "0 * * * *" }, timeZone: "UTC" });
    const other = await invoke<{ id: string }>(page, "save", null, { name: "Weekly review", instructions: "Review.", chat: { kind: "bot", id: nova.id }, schedule: { kind: "weekly", time: "17:00", days: [5] }, timeZone: "UTC" });
    await invoke(page, "save", other.id, { name: "Friday review" });
    await invoke(page, "setEnabled", other.id, false);
    const token = await invoke<string>(page, "remove", other.id);
    await invoke(page, "undo", token);
    await app.close(); app = undefined;

    // Ten minutes past the second hour from now: exactly two occurrences passed while the app was closed,
    // whatever the minute this test runs at (a flat two hours and ten minutes crosses three after :50).
    gateway.script([{ text: "Inbox checked." }]);
    const now = Date.now(), hour = 3_600_000;
    launched = await launch(root, gateway, Math.floor(now / hour) * hour + 2 * hour + 10 * 60_000 - now); app = launched.app; page = launched.page;
    // The catch-up ran before this test signed in, so the late run waits for sign-in; check again now.
    await expect.poll(async () => (await page.evaluate(() => window.desktop.state())).connected).toBe(true);
    await invoke(page, "testAdvanceClock", 0);
    await expect.poll(async () => (await snapshot(page)).runs.find((run) => run.automationId === hourly.id && run.status !== "missed")?.status, { timeout: 30_000 }).toBe("done");
    const state = await snapshot(page);
    const runs = state.runs.filter((run) => run.automationId === hourly.id);
    expect(runs.map((run) => run.status).sort()).toEqual(["done", "missed"]);
    expect(runs.find((run) => run.status === "done")!.cause).toBe("late");
    expect(state.missed).toBe(1);
    expect(state.automations.find((entry) => entry.id === other.id)).toMatchObject({ name: "Friday review", enabled: false });
    expect(gateway.completions()).toHaveLength(1);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew automations: an unattended run stops at five declined tools", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-auto-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway); app = launched.app; const page = launched.page;
    const nova = await makeBot(page, "Nova");
    const automation = await invoke<{ id: string }>(page, "save", null, { name: "Tidy", instructions: "Write notes.", chat: { kind: "bot", id: nova.id }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC" });
    const write = (index: number) => ({ calls: [{ name: "write", arguments: { path: `note-${index}.md`, content: "x" } }] });
    gateway.script([write(1), write(2), write(3), write(4), write(5), write(6), { text: "Gave up." }]);
    await invoke(page, "runNow", automation.id);
    for (let denied = 0; denied < 5; denied += 1) {
      await expect.poll(() => page.evaluate(async () => (await window.desktop.toolReviews()).length), { timeout: 30_000 }).toBe(1);
      await page.evaluate(async () => { const [review] = await window.desktop.toolReviews(); await window.desktop.decideTool(review!.id, "deny"); });
    }
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("limit");
    expect((await snapshot(page)).runs.at(-1)!.detail).toBe("Stopped after 5 tool requests were declined.");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew automations: the page pauses, runs, edits, deletes with undo, keeps it all after a restart, and shows the week", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-auto-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    let launched = await launch(root, gateway); app = launched.app; let page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    const nova = await makeBot(page, "Nova");
    await invoke(page, "save", null, { name: "Morning brief", instructions: "Summarize my day.", chat: { kind: "bot", id: nova.id }, schedule: { kind: "daily", time: "09:00" }, timeZone: "UTC" });
    await invoke(page, "save", null, { name: "Standup", instructions: "Post the standup.", chat: { kind: "bot", id: nova.id }, schedule: { kind: "weekdays", time: "10:00" }, timeZone: "UTC" });
    await openWorkspaceEntry(page, "Automations");
    const automations = page.getByRole("region", { name: "Automations" });
    await expect(automations.getByRole("switch", { name: "Morning brief", exact: true })).toBeChecked();

    await automations.getByRole("button", { name: /^Morning brief, / }).click();
    const panel = automations.getByRole("complementary", { name: "Morning brief" });
    await panel.getByRole("button", { name: "Pause", exact: true }).click();
    await expect(automations.getByRole("switch", { name: "Morning brief", exact: true })).not.toBeChecked();

    gateway.script([{ text: "Your day is clear." }]);
    await panel.getByRole("button", { name: "Run now" }).click();
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    await expect(panel.getByRole("region", { name: "Recent runs" })).toContainText(/done|Done/);

    await panel.getByRole("button", { name: "Edit", exact: true }).click();
    const editor = page.getByRole("dialog", { name: "Edit Morning brief" });
    await editor.getByLabel("Name", { exact: true }).fill("Daily brief");
    await editor.getByRole("button", { name: "Save" }).click();
    await expect(automations.getByRole("complementary", { name: "Daily brief" })).toBeVisible();

    await automations.getByRole("button", { name: /^Standup, / }).click();
    await automations.getByRole("complementary", { name: "Standup" }).getByRole("button", { name: "More" }).click();
    await page.getByRole("menuitem", { name: "Delete" }).click();
    await expect(automations.getByRole("switch", { name: "Standup", exact: true })).toHaveCount(0);
    await page.getByRole("button", { name: "Undo" }).click();
    await expect(automations.getByRole("switch", { name: "Standup", exact: true })).toBeChecked();

    await app.close(); app = undefined;
    launched = await launch(root, gateway); app = launched.app; page = launched.page;
    const state = await snapshot(page);
    expect(state.automations.map((entry) => [entry.name, entry.enabled]).sort()).toEqual([["Daily brief", false], ["Standup", true]]);
    expect(state.runs.filter((run) => run.status === "done")).toHaveLength(1);

    await openWorkspaceEntry(page, "Automations");
    const reopened = page.getByRole("region", { name: "Automations" });
    await reopened.getByRole("radio", { name: "Calendar" }).click();
    await reopened.getByRole("radio", { name: "Week", exact: true }).click();
    // The next weekday occurrences of Standup are drawn in the week grid.
    const nextStandup = state.automations.find((entry) => entry.name === "Standup")!.nextAt!;
    const weekStart = (() => { const day = new Date(state.now); const back = (day.getUTCDay() + 6) % 7; return Date.UTC(day.getUTCFullYear(), day.getUTCMonth(), day.getUTCDate() - back); })();
    const expected = [0, 1, 2, 3, 4].map((offset) => weekStart + offset * 86_400_000 + 10 * 3_600_000).filter((at) => at >= nextStandup).length;
    await expect(reopened.getByTitle(/Standup/)).toHaveCount(expected || 0);
    if (!expected) {
      await reopened.getByRole("button", { name: "Next week" }).click();
      await expect(reopened.getByTitle(/Standup/)).toHaveCount(5);
    }
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew automations: a goal keeps working turn after turn until the bot says it is done", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-auto-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway); app = launched.app; const page = launched.page;
    const nova = await makeBot(page, "Nova");
    gateway.script([
      { calls: [{ name: "goal_progress", arguments: { note: "First draft written." } }] },
      { text: "Draft one is in haiku.md." },
      { calls: [{ name: "goal_done", arguments: { summary: "The haiku is final." } }] },
      { text: "All done." },
    ]);
    await invoke(page, "startGoal", { kind: "bot", id: nova.id }, "Write a haiku about the sea", { maxTurns: 5 });
    await expect.poll(async () => (await snapshot(page)).goals[0]?.status, { timeout: 30_000 }).toBe("done");
    const goal = (await snapshot(page)).goals[0]!;
    expect(goal).toMatchObject({ turns: 2, progress: "The haiku is final." });
    const requests = gateway.completions();
    expect(lastUserText(requests[0]!)).toContain("Goal: Write a haiku about the sea");
    expect(JSON.stringify(requests[0]!.tools)).toContain("goal_done");
    expect(lastUserText(requests[2]!)).toContain("Turn 2 of 5");
    expect(lastUserText(requests[2]!)).toContain("First draft written.");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew automations: a program routine runs locally first and skips the model when it finds nothing", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-auto-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway); app = launched.app; const page = launched.page;
    const nova = await makeBot(page, "Nova");
    const quiet = await invoke<{ id: string }>(page, "save", null, { name: "Quiet check", instructions: "Report.", chat: { kind: "bot", id: nova.id }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC",
      script: { source: "const out = await shell('echo 0'); return out.stdout.trim() !== '0';", tools: ["shell"] } });
    await invoke(page, "runNow", quiet.id);
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    expect((await snapshot(page)).runs.at(-1)!.summary).toContain("did not run");
    expect(gateway.completions()).toHaveLength(0);

    gateway.script([{ text: "Three new files." }]);
    const busy = await invoke<{ id: string }>(page, "save", null, { name: "Busy check", instructions: "Report.", chat: { kind: "bot", id: nova.id }, schedule: { kind: "daily", time: "23:00" }, timeZone: "UTC",
      script: { source: "return 'Found ' + (await shell('echo 3')).stdout.trim() + ' new files';", tools: ["shell"] } });
    await invoke(page, "runNow", busy.id);
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    expect(lastUserText(gateway.completions().at(-1)!)).toContain("Found 3 new files");
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew automations: start a goal from the message box, see it in the header, stop it; read the health report", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-auto-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launch(root, gateway); app = launched.app; const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await makeBot(page, "Nova");
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Nova", exact: true }).click();
    // A slow first turn, so the goal is still working when the test stops it.
    gateway.script([{ text: "Starting.", delayMs: 20_000 }]);
    await page.getByRole("button", { name: "Add", exact: true }).click();
    await page.getByRole("menuitemcheckbox", { name: /Work until done/ }).click();
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Tidy the notes folder"); await input.press("Enter");
    // The header carries one quiet item ("Goal · turn 1 of 20"); the goal itself is its tooltip.
    await expect(page.getByLabel("Goal", { exact: true }).first()).toHaveAttribute("title", "Tidy the notes folder", { timeout: 30_000 });
    await expect.poll(async () => (await snapshot(page)).goals[0]?.status).toBe("working");
    await page.getByRole("button", { name: "Stop" }).first().click();
    await expect.poll(async () => (await snapshot(page)).goals[0]?.status, { timeout: 30_000 }).toBe("stopped");

    await openWorkspaceEntry(page, "Automations");
    await page.getByRole("region", { name: "Automations" }).locator("header").getByRole("button", { name: "More" }).click();
    await page.getByRole("menuitem", { name: "Health" }).click();
    await expect(page.getByRole("dialog", { name: "Health" })).toContainText("0 on, 0 paused");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
