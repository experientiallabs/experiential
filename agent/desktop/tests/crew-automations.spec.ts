import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import type { AutomationsSnapshot } from "../src/main/crew/automations/types.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
type Message = { role: string; content: unknown };
const lastUserText = (body: Record<string, unknown>) => JSON.stringify((body.messages as Message[]).filter((message) => message.role === "user").at(-1)?.content ?? "");

async function launch(root: string, gateway: FakeGateway, offsetMs = 0): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: [] } : { args: [resolve(".")] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_CREW_TEST_CLOCK: "1", EXP_CODE_CREW_TEST_CLOCK_OFFSET_MS: String(offsetMs), TZ: "UTC" },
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
  return page.evaluate((name) => window.desktop.crew.saveBot(null, { name, role: "Assistant", personality: "You help.", model: "experiential-large", color: "blue" }), name);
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
    await expect(page.getByText(/Set up: Once on .*, Nova: Stretch/)).toBeVisible();
    expect((await snapshot(page)).automations).toEqual([expect.objectContaining({ name: "Stretch", createdBy: "bot", enabled: true })]);

    gateway.script([{ text: "Time to stretch!" }]);
    await invoke(page, "testAdvanceClock", 2 * 60_000);
    await expect.poll(async () => (await snapshot(page)).runs.at(-1)?.status, { timeout: 30_000 }).toBe("done");
    expect(lastUserText(gateway.completions().at(-1)!)).toContain("Automation \\\"Stretch\\\"");
    await expect(page.getByText("Time to stretch!")).toBeVisible();
    await expect(page.getByRole("region", { name: "Automation run" })).toContainText("Stretch");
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

    // Two hours and ten minutes later: two occurrences passed while the app was closed.
    gateway.script([{ text: "Inbox checked." }]);
    launched = await launch(root, gateway, 2 * 3_600_000 + 10 * 60_000); app = launched.app; page = launched.page;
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
