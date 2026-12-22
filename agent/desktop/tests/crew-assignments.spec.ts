import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const SHOTS = join(homedir(), ".explabs-ops/desktop-ui/parity/built/p8");

async function launchCrew(root: string, gateway: FakeGateway, ready: (page: Page) => Promise<void>): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true,
    ...(process.env.EXP_DESKTOP_EXECUTABLE ? { executablePath: process.env.EXP_DESKTOP_EXECUTABLE, args: ["--use-mock-keychain"] } : { args: [resolve("."), "--use-mock-keychain"] }),
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
      ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_CREW_TEST_HOSTS: "mcp.docs.example=93.184.216.34,docs.internal-corp.example=10.20.0.4" },
  });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await ready(page);
  return { app, page };
}

interface Record { id: string; status: string; outcome?: string; parentId: string | null; question?: string; assignee: { name: string }; task: string }
const assignments = (page: Page, conversationId: string) => page.evaluate((id) => window.desktop.crew.invoke("assignments", "list", id), conversationId) as Promise<Record[]>;
const systemOf = (body: unknown) => JSON.stringify((body as { messages: { role: string; content: unknown }[] }).messages.filter((message) => message.role === "system"));
const toolResults = (body: unknown) => JSON.stringify((body as { messages: { role: string; content: unknown }[] }).messages.filter((message) => message.role === "tool"));

/** Light and dark, at the default width and at the 780px minimum. */
async function shots(app: ElectronApplication, page: Page, name: string) {
  if (process.env.CREW_SHOTS !== "1") return;
  await mkdir(SHOTS, { recursive: true });
  for (const width of [1220, 780]) {
    await app.evaluate(({ BrowserWindow }, size) => BrowserWindow.getAllWindows()[0]!.setSize(size, 820), width);
    await page.waitForTimeout(250);
    const suffix = width === 780 ? "-780" : "";
    await page.screenshot({ path: join(SHOTS, `K-${name}-light${suffix}.png`) });
    await page.emulateMedia({ colorScheme: "dark" });
    await page.screenshot({ path: join(SHOTS, `K-${name}-dark${suffix}.png`) });
    await page.emulateMedia({ colorScheme: "light" });
  }
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1220, 820));
}

test("Crew assignments: hand-offs are recorded, a teammate's question reaches the user, Stop cancels the team, bot tools", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-assign-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Launch team", exact: true }).click();
    const team = await page.evaluate(async () => (await window.desktop.crew.roster()).channels.find((channel) => channel.name === "Launch team")!.conversationId);
    const input = page.getByRole("textbox", { name: "Message" });
    const review = page.getByRole("region", { name: "Tool approval" });

    // The lead hands research to Orin, who stops to ask the user something.
    gateway.script([
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Research the launch market.", agent: "orin" }] } }] },
      { text: "I found two growing regions.\nNEEDS INPUT: Which region should I cover first?\nDefault: Europe" },
      { text: "Orin needs to know which region to cover first." },
    ]);
    await input.fill("Research the market for our launch");
    await input.press("Enter");
    await expect(review.getByRole("heading", { name: "Hand tasks to teammates", exact: true })).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    const card = page.getByRole("region", { name: "Handed to Orin" });
    await expect(card).toContainText("Waiting for you", { timeout: 30_000 });
    await expect(card.getByRole("group", { name: "Orin asks" })).toContainText("Which region should I cover first?");
    await expect(card).toContainText("I found two growing regions.");
    let records = await assignments(page, team);
    expect(records).toMatchObject([{ status: "waiting", question: "Which region should I cover first?", assignee: { name: "Orin" } }]);
    expect(JSON.stringify(gateway.completions()[1])).toContain("[From Nova, lead of");
    await shots(app, page, "handoff-question");

    // The default is one tap: it goes to the lead, which hands the task back; then it reads the assignments.
    gateway.script([
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Research the launch market in Europe.", agent: "orin" }] } }] },
      { text: "Europe grows 12% a year." },
      // The app reads the run log every 100 ms; a real model call takes longer than that.
      { calls: [{ name: "assignment_status", arguments: {} }], delayMs: 600 },
      { text: "Orin covered Europe: it grows 12% a year." },
    ]);
    await card.getByRole("button", { name: "Europe", exact: true }).click();
    // The person sees their answer, never the routing text the lead reads.
    await expect(page.getByText("You answered Orin: Europe")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByText("(assignment ", { exact: false })).toHaveCount(0);
    await expect(page.getByText("Orin covered Europe", { exact: false })).toBeVisible({ timeout: 30_000 });
    records = await assignments(page, team);
    expect(records.map((record) => [record.status, record.parentId === records[0]!.id])).toEqual([["done", false], ["done", true]]);
    expect(records[0]!.outcome).toContain(`continued as ${records[1]!.id}`);
    const status = toolResults(gateway.completions().at(-1));
    expect(status).toContain("Open (0)");
    expect(status).toContain("Recently ended (2");

    // Stop cancels the open hand-off (refusals of overlapping work are covered by assignments.test.ts).
    gateway.script([
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Draft the launch plan in detail for all regions.", agent: "orin" }] } }] },
      { text: "slow draft", delayMs: 60_000 },
    ]);
    await input.fill("Draft the plan");
    await input.press("Enter");
    const drafting = page.getByRole("region", { name: "Handed to Orin" }).last();
    await expect(drafting).toContainText("Working", { timeout: 30_000 });
    await expect.poll(async () => (await assignments(page, team)).at(-1)?.status).toBe("working");
    await shots(app, page, "handoff-working");
    await page.getByLabel("Stop", { exact: true }).click();
    await expect.poll(async () => (await assignments(page, team)).at(-1)?.status, { timeout: 30_000 }).toBe("cancelled");
    await expect(drafting).toContainText("Stopped");
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0, { timeout: 30_000 });

    // A secret goes on a secure card: the bot gets a handle, never the text.
    gateway.script([
      { calls: [{ name: "request_credential", arguments: { credential_id: "docs_key", label: "Docs API key", reason: "The Docs server needs a key.", placeholder: "dk_..." } }] },
      { text: "Thanks, I have the handle." },
    ]);
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    await input.fill("I'll give you the docs key");
    await input.press("Enter");
    const secure = page.getByRole("region", { name: "Credential: Docs API key" });
    await expect(secure.getByRole("textbox", { name: "Docs API key" }).or(secure.locator("input[type=password]"))).toBeVisible({ timeout: 30_000 });
    await shots(app, page, "credential-card");
    await secure.locator("input[type=password]").fill("dk_live_secret_value");
    await secure.getByRole("button", { name: "Save securely" }).click();
    await expect(page.getByText("Thanks, I have the handle.")).toBeVisible({ timeout: 30_000 });
    await expect(secure).toContainText("Saved as credential:docs_key");
    expect(JSON.stringify(gateway.requests.map((request) => request.body ?? null))).not.toContain("dk_live_secret_value");
    expect(toolResults(gateway.completions().at(-1))).toContain("credential:docs_key");
    // Nova adds an MCP server the user named: it is saved turned off.
    gateway.script([
      { calls: [{ name: "mcp_server", arguments: { action: "add", name: "Docs", transport: "http", url: "https://mcp.docs.example/mcp" } }] },
      { text: "Added Docs. Turn it on in Settings when you want it." },
    ]);
    await input.fill("Add the docs MCP server at https://mcp.docs.example/mcp");
    await input.press("Enter");
    await expect(review).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    const server = page.getByRole("region", { name: "MCP server Docs" });
    await expect(server).toContainText("Added, off", { timeout: 30_000 });
    const docs = await page.evaluate(async () => (await window.desktop.connectors()).find((entry) => entry.name === "Docs" || entry.label === "Docs"));
    expect(docs).toBeTruthy();
    expect(docs).toMatchObject({ enabled: false });
    await shots(app, page, "mcp-added");

    // A server the user named that resolves inside a private network is refused for the bot; nothing is saved.
    gateway.script([
      { calls: [{ name: "mcp_server", arguments: { action: "add", name: "Corp docs", transport: "http", url: "https://docs.internal-corp.example/mcp" } }] },
      { text: "That one has to be added by you." },
    ]);
    await input.fill("Add the docs server at https://docs.internal-corp.example/mcp");
    await input.press("Enter");
    await expect(page.getByText("That one has to be added by you.")).toBeVisible({ timeout: 30_000 });
    expect(toolResults(gateway.completions().at(-1))).toContain("A bot can add only a server at a public https address");
    expect(await page.evaluate(async () => (await window.desktop.connectors()).some((entry) => entry.name === "Corp docs"))).toBe(false);

    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});

test("Crew assignments: at Full access the lead answers its teammate's question itself, shown as Picked by the lead, and nothing waits for the user", async () => {
  const root = await mkdtemp(join(tmpdir(), "exp-crew-assign-pick-"));
  const gateway = await startFakeGateway([], MODELS);
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await page.getByRole("button", { name: "Create this crew" }).click();
    await page.getByRole("navigation", { name: "Crew" }).getByRole("button", { name: "Launch team", exact: true }).click();
    const team = await page.evaluate(async () => (await window.desktop.crew.roster()).channels.find((channel) => channel.name === "Launch team")!.conversationId);
    // Nova works at Full access: its teammates' work needs no approval strip, and it may decide their questions.
    await page.evaluate(async () => {
      const nova = (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!;
      await window.desktop.crew.patchBot(nova.id, { settings: { approval: { level: "full", allowlist: [] } } });
    });
    // Orin asks; the lead decides itself in the same run and hands the task back with its answer.
    gateway.script([
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Name the launch.", agent: "orin" }] } }] },
      { text: "I drafted two names.\nNEEDS INPUT: Which name should we use?\nDefault: Comet" },
      // Handed back at once: the question is on record before the hand-back is judged, however fast the model answers.
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Name the launch.", agent: "orin", answer: "Comet" }] } }] },
      { text: "The launch is called Comet." },
      { text: "Orin named the launch Comet." },
    ]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Name our launch");
    await input.press("Enter");
    await expect(page.getByText("Orin named the launch Comet.")).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("region", { name: "Tool approval" })).toHaveCount(0);
    expect(systemOf(gateway.completions()[0]!)).toContain("you work at Full access, so when a teammate stops to ask");
    await expect.poll(() => page.evaluate(async () => (await window.desktop.state()).active.length), { timeout: 30_000 }).toBe(0);
    const first = page.getByRole("region", { name: "Handed to Orin" }).first();
    const question = first.getByRole("group", { name: "Orin's question" });
    await expect(question).toContainText("Which name should we use?");
    await expect(question).toContainText("Picked by Nova: Comet");
    await expect(question.getByRole("button", { name: "Change" })).toBeVisible();
    await expect(page.getByRole("textbox", { name: /^Answer / })).toHaveCount(0);
    const records = await assignments(page, team);
    expect(records.map((record) => record.status)).toEqual(["done", "done"]);
    expect(records[0]!.outcome).toBe(`answered by Nova; continued as ${records[1]!.id}`);
    expect(records[1]!.parentId).toBe(records[0]!.id);
    // Its history: asked, then answered by the requester, then done.
    expect((records[0] as unknown as { events: { status: string; note?: string }[] }).events.map((event) => event.status)).toEqual(["queued", "working", "needs_input", "done"]);
    // Change puts a reply to the lead in the message box.
    await question.getByRole("button", { name: "Change" }).click();
    await expect(input).toHaveValue(/For Orin's question \("Which name should we use\?"\), use this answer instead: /);
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
