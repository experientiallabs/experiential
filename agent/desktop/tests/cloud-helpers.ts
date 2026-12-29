/**
 * Shared launch and steps for the cloud sessions e2e (cloud-classic*.spec.ts, cloud-crew*.spec.ts):
 * Exp Desktop, classic or Crew, headless with the mock keychain, signed in to the fake gateway and
 * reading the cloud agents API from the fake cloud server (never a real Experiential API).
 */
import { _electron as electron, expect, type ElectronApplication, type Locator, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { fakeWorkspaceRoot, startFakeCloudAgents, type CloudAgentsRequest, type FakeCloudAgents, type FakeCloudAgentsOptions, type FakeRunStep } from "../../src/testing/fake-cloud-agents.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { MODELS } from "./crew-helpers.js";

export const KEY = "xpl_test_cloud_sessions";

export interface CloudRun {
  app: ElectronApplication;
  page: Page;
  cloud: FakeCloudAgents;
  gateway: FakeGateway;
  root: string;
}

export interface CloudLaunch {
  variant: "classic" | "crew";
  /** Opens the first-run start screen ("How do you want to start?") instead of turning onboarding off. */
  firstRun?: boolean;
  /** Fake cloud server options. */
  cloud?: FakeCloudAgentsOptions;
  /** Runs against the fake cloud (and the fake gateway) before the app starts (pre-created agents, their states, scripts, the catalog). */
  before?(cloud: FakeCloudAgents, gateway: FakeGateway): Promise<void>;
}

/** Launches the app, runs `body`, then asserts no page error and cleans everything up. */
export async function withCloud(options: CloudLaunch, body: (run: CloudRun) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), `exp-cloud-${options.variant}-`));
  const gateway = await startFakeGateway([], MODELS);
  const cloud = await startFakeCloudAgents(options.cloud);
  let app: ElectronApplication | undefined;
  try {
    await options.before?.(cloud, gateway);
    const saved = await holdTestCredentials(root);
    app = await electron.launch({ chromiumSandbox: true,
      ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
        ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
        EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
        EXP_CODE_DESKTOP_CLOUD_ORIGIN: cloud.origin,
        ...(options.variant === "crew" ? { EXP_CODE_DESKTOP_VARIANT: "crew" } : {}),
        ...(options.firstRun ? {} : { EXP_CODE_DESKTOP_ONBOARDING: "off" }) },
    });
    await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: KEY, baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
    const page = await app.firstWindow();
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
    await body({ app, page, cloud, gateway, root });
    expect(errors).toEqual([]);
  } finally {
    await app?.close();
    await gateway.close();
    await cloud.close();
    await rm(root, { recursive: true, force: true });
  }
}

/** Creates an agent through the fake's HTTP API, as another window or the web would. */
export async function createAgent(cloud: FakeCloudAgents, body: Record<string, unknown>): Promise<string> {
  const response = await fetch(`${cloud.origin}/api/cloud-agents`, {
    method: "POST", headers: { authorization: `Bearer ${KEY}`, "content-type": "application/json" },
    body: JSON.stringify({ model: "claude-fable-5.1", ...body }),
  });
  if (response.status !== 201) throw new Error(`create answered ${response.status}: ${await response.text()}`);
  return ((await response.json()) as { agent: { agentId: string } }).agent.agentId;
}

/** Waits until the app has read the capabilities (so a hidden surface is hidden for the right reason). */
export async function capabilitiesRead(cloud: FakeCloudAgents): Promise<void> {
  await expect.poll(() => cloud.calls("GET", "/api/cloud-agents/capabilities").length).toBeGreaterThan(0);
}

/** Requests whose path matches, with this method. */
export function callsMatching(cloud: FakeCloudAgents, method: string, pattern: RegExp): CloudAgentsRequest[] {
  return cloud.requests.filter((request) => request.method === method && pattern.test(request.path));
}

/** The one agent the fake holds with this name. */
export function agentNamed(cloud: FakeCloudAgents, name: string): Record<string, unknown> & { agentId: string } {
  const agent = cloud.agents().find((entry) => entry.name === name);
  if (!agent) throw new Error(`No cloud agent named ${name}.`);
  return agent as Record<string, unknown> & { agentId: string };
}

export const chat = (page: Page): Locator => page.getByTestId("cloud-chat");
export const composerBox = (page: Page): Locator => page.getByTestId("cloud-composer").getByRole("textbox");
export const stopButton = (page: Page): Locator => page.getByTestId("cloud-composer").getByRole("button", { name: "Stop", exact: true });

export async function sendCloud(page: Page, text: string): Promise<void> {
  await composerBox(page).fill(text);
  await composerBox(page).press("Enter");
}

/** Crew's right-hand panel for a cloud bot (its state, Keep on, schedule, usage and the session menu). */
export const panel = (page: Page): Locator => page.getByTestId("cloud-panel");

/**
 * Opens the open session's menu and returns it: the chat bar's "…" in classic, the cloud panel's "…"
 * in Crew (a cloud bot's chat has no bar of its own there).
 */
export async function cloudMenu(page: Page, name: string, host: Locator = chat(page)): Promise<Locator> {
  await host.getByRole("button", { name: `Actions for ${name}`, exact: true }).click();
  const menu = page.getByRole("menu", { name: `Actions for ${name}` });
  await expect(menu).toBeVisible();
  return menu;
}

/** Picks a menu entry by its label (Keep on carries a hint, so it is matched at the start). */
export async function cloudMenuItem(page: Page, name: string, item: string | RegExp, host?: Locator): Promise<void> {
  const menu = await cloudMenu(page, name, host);
  await menu.locator("[role^=menuitem]").filter({ hasText: item }).first().click();
}

/** Chooses a Repeat option in an open schedule form. */
export async function chooseRepeat(page: Page, dialog: Locator, option: string): Promise<void> {
  await dialog.getByRole("button", { name: /^Repeat: / }).click();
  await page.getByRole("menu", { name: "Repeat" }).getByRole("menuitemcheckbox", { name: option, exact: true }).click();
}

/** Types a time into the schedule form's Time field. */
export async function chooseTime(page: Page, dialog: Locator, time: string): Promise<void> {
  await dialog.getByRole("button", { name: /^Time: / }).click();
  const picker = page.getByRole("dialog", { name: "Time" });
  await picker.getByRole("textbox", { name: "Time" }).fill(time);
  await picker.getByRole("textbox", { name: "Time" }).press("Enter");
  await expect(picker).toHaveCount(0);
}

/** Chooses a time zone in the schedule form. */
export async function chooseZone(page: Page, dialog: Locator, zone: string): Promise<void> {
  await dialog.getByRole("button", { name: /^Time zone: / }).click();
  await page.getByRole("menu", { name: "Time zone" }).getByRole("menuitemcheckbox", { name: zone, exact: true }).click();
}

/** A run script showing every kind the turn view draws, plus one kind this app does not know. */
export const RICH_SCRIPT = [
  { type: "thinking", delta: "Planning the digest quietly." },
  { type: "tool_start", id: "t1", name: "bash", args: { command: "ls issues" } },
  { type: "tool_end", id: "t1", name: "bash", isError: false, output: "issue-1.md", durationMs: 5 },
  { type: "todo", items: [{ content: "Read the new issues", status: "completed" }, { content: "Write the digest", status: "pending" }] },
  { type: "brand_new_kind", sparkle: true },
  { type: "text", delta: "The digest is ready." },
  { type: "turn", model: "", inputTokens: 100, cachedInputTokens: 0, outputTokens: 10, costUsd: null, durationMs: 20, stopReason: "end_turn" },
  { type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 0 },
];

/** Asserts a turn drew the rich script: reasoning collapsed, one step, the todo list, the quiet unknown-kind row. */
export async function expectRichTurn(page: Page): Promise<void> {
  const view = chat(page);
  await expect(view.getByText("The digest is ready.")).toBeVisible({ timeout: 15_000 });
  const reasoning = view.locator("details", { has: page.locator("summary", { hasText: "Reasoning" }) });
  await expect(reasoning).toHaveCount(1);
  await expect(reasoning).not.toHaveAttribute("open", /.*/);
  await expect(view.getByText("Planning the digest quietly.")).toBeHidden();
  await expect(view.getByText("1 step", { exact: true })).toBeVisible();
  await expect(view.getByText("Work completed")).toBeVisible();
  await expect(view.getByText("Read the new issues")).toBeVisible();
  await expect(view.getByText("Write the digest")).toBeVisible();
  await expect(view.getByTestId("cloud-unsupported")).toHaveText("1 step this app cannot show yet");
  await expect(view.getByRole("alert")).toHaveCount(0);
}

/** The id of the run the session last started. */
export function lastRunId(cloud: FakeCloudAgents, agentId: string): string {
  const run = cloud.runs(agentId).at(-1);
  if (!run) throw new Error("No run yet.");
  return String(run.run.runId);
}

/** Crew's roster row of a bot (its button in the sidebar). */
export const crewBotRow = (page: Page, name: string): Locator =>
  page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: new RegExp(`^${name}`) }).first();

/** A local Crew bot outside every channel (Move to cloud refuses a channel member), saved the way the roster's editor saves one. */
export async function localBot(page: Page, name: string): Promise<void> {
  await page.evaluate((botName) => window.desktop.crew.saveBot(null, { name: botName, role: "Analyst", personality: "You read the numbers and say what changed.", model: "experiential-large", color: "teal" }), name);
  await expect(crewBotRow(page, name)).toBeVisible();
}

/** Records what the app opens in the browser (headless opens nothing), read back with `openedUrls`. */
export async function recordOpened(app: ElectronApplication): Promise<void> {
  await app.evaluate(({ shell }) => {
    const store = globalThis as unknown as { cloudOpened: string[] };
    store.cloudOpened = [];
    shell.openExternal = async (url: string) => { store.cloudOpened.push(url); };
  });
}
export const openedUrls = (app: ElectronApplication): Promise<string[]> =>
  app.evaluate(() => (globalThis as unknown as { cloudOpened?: string[] }).cloudOpened ?? []);

/** Answers the next save dialogs with `path` (headless tests have no dialog to click). */
export async function answerSave(app: ElectronApplication, path: string): Promise<void> {
  await app.evaluate(({ dialog }, target) => {
    dialog.showSaveDialog = (async () => ({ canceled: false, filePath: target })) as typeof dialog.showSaveDialog;
  }, path);
}

/** A 1x1 PNG, for an image preview. */
export const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==", "base64");

/** File requests the fake answered for an agent (the listing and the content route). */
export const fileCalls = (cloud: FakeCloudAgents, agentId: string): CloudAgentsRequest[] =>
  cloud.requests.filter((request) => request.method === "GET" && request.path.startsWith(`/api/cloud-agents/${agentId}/files`));

/** Tool steps that wrote and edited a file in the workspace (absolute and `file_path` spellings). */
/** A turn writing two files inside the agent's workspace root and one outside it (never clickable). */
export function fileToolScript(agentId: string): FakeRunStep[] {
  const root = fakeWorkspaceRoot(agentId);
  return [
    { type: "tool_start", id: "w1", name: "write", args: { path: `${root}/notes/today.md`, content: "# Today\n" } },
    { type: "tool_end", id: "w1", name: "write", isError: false, output: "Wrote notes/today.md", durationMs: 3 },
    { type: "tool_start", id: "e1", name: "edit", args: { file_path: `${root}/README.md`, old_string: "a", new_string: "b" } },
    { type: "tool_end", id: "e1", name: "edit", isError: false, output: "Edited README.md", durationMs: 3 },
    { type: "tool_start", id: "w2", name: "write", args: { path: "/tmp/scratch.txt", content: "x" } },
    { type: "tool_end", id: "w2", name: "write", isError: false, output: "Wrote /tmp/scratch.txt", durationMs: 3 },
    { type: "text", delta: "Notes written." },
    { type: "run_end", status: "complete", turns: 1, costUsd: 0, durationMs: 0 },
  ];
}
