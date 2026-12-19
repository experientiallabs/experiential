import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";
import { openBotSettings } from "./crew-profile-tabs.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const SHOTS = join(homedir(), ".explabs-ops/desktop-ui/parity/built/p8");

async function launchCrew(root: string, gateway: FakeGateway, ready: (page: Page) => Promise<void>): Promise<{ app: ElectronApplication; page: Page }> {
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
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  await ready(page);
  return { app, page };
}

/** A local MCP server with a read tool and a write tool and no sign-in, as a custom connector. */
async function startToolServer(): Promise<{ url: string; close(): Promise<void> }> {
  const body = async (request: IncomingMessage) => { let text = ""; for await (const chunk of request) text += chunk; return text; };
  const server: Server = createServer(async (request, response) => {
    if (new URL(request.url ?? "/", "http://x").pathname !== "/mcp") { response.writeHead(404).end(); return; }
    if (request.method === "DELETE") { response.writeHead(204).end(); return; }
    if (request.method !== "POST") { response.writeHead(405).end(); return; }
    const rpc = JSON.parse(await body(request)) as { id?: number; method: string; params: { protocolVersion?: string } };
    if (rpc.id === undefined) { response.writeHead(202).end(); return; }
    const result = rpc.method === "initialize" ? { protocolVersion: rpc.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "tracker", version: "1" } }
      : rpc.method === "tools/list" ? { tools: [
        { name: "search_issues", description: "Search issues", inputSchema: { type: "object", properties: {} }, annotations: { readOnlyHint: true } },
        { name: "create_issue", description: "Create an issue", inputSchema: { type: "object", properties: {} } },
      ] } : { content: [{ type: "text", text: "ok" }] };
    response.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ jsonrpc: "2.0", id: rpc.id, result }));
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  const address = server.address() as { port: number };
  return { url: `http://127.0.0.1:${address.port}/mcp`, close: () => new Promise((done) => { server.closeAllConnections(); server.close(() => done()); }) };
}

const toolNames = (body: Record<string, unknown>) => ((body.tools ?? []) as { function?: { name?: string } }[]).map((tool) => tool.function?.name ?? "");
const systemOf = (body: Record<string, unknown>) => String((body.messages as { role: string; content: unknown }[]).find((message) => message.role === "system")?.content ?? "");

async function shots(app: ElectronApplication, page: Page, name: string, at: "top" | "bottom" = "top") {
  await mkdir(SHOTS, { recursive: true });
  for (const [width, suffix] of [[1220, ""], [780, "-780"]] as const) {
    await app.evaluate(({ BrowserWindow }, w) => BrowserWindow.getAllWindows()[0]!.setSize(w, 860), width);
    await page.waitForTimeout(250);
    const show = page.getByRole("button", { name: "Show workspace" });
    if (name.startsWith("tools-") && await show.isVisible()) { await show.click(); await page.waitForTimeout(250); }
    await page.evaluate((bottom) => document.querySelectorAll(".workspace-pane, .crew-profile, .workspace-panel").forEach((element) => { element.scrollTop = bottom ? element.scrollHeight : 0; }), at === "bottom");
    for (const scheme of ["light", "dark"] as const) {
      await page.emulateMedia({ colorScheme: scheme });
      await page.screenshot({ path: join(SHOTS, `B-${name}-${scheme}${suffix}.png`) });
    }
  }
  await page.emulateMedia({ colorScheme: "light" });
  await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1220, 860));
}

test("Crew tools: per-bot groups, an excluded app tool and the tool-call limit shape that bot's next request only", async () => {
  test.setTimeout(240_000);
  const root = await mkdtemp(join(tmpdir(), "exp-crew-tools-"));
  const gateway = await startFakeGateway([], MODELS);
  const server = await startToolServer();
  let app: ElectronApplication | undefined;
  try {
    const launched = await launchCrew(root, gateway, (page) => expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible());
    app = launched.app;
    const page = launched.page;
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.setSize(1220, 860));
    // The tool budget line is Advanced mode's (off in a fresh profile): turn it on, as Settings > General does.
    await page.evaluate(() => localStorage.setItem("exp-code.settings.advanced", "on"));
    await page.getByRole("button", { name: "Create this crew" }).click();
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await expect(sidebar.getByRole("button", { name: "Nova", exact: true })).toBeVisible();
    // Nova and Orin may both use the tracker app.
    await page.evaluate(async (url) => {
      await window.desktop.addConnector("Tracker", url);
      const tracker = (await window.desktop.connectors()).find((row) => row.name === "Tracker")!;
      for (const bot of (await window.desktop.crew.roster()).bots.filter((entry) => entry.name === "Nova" || entry.name === "Orin")) {
        await window.desktop.crew.setConnectors(bot.id, [tracker.id]);
      }
    }, server.url);
    const trackerId = await page.evaluate(async () => (await window.desktop.connectors()).find((row) => row.name === "Tracker")!.id);

    const input = page.getByRole("textbox", { name: "Message" });
    async function ask(name: string, reply: string) {
      gateway.script([{ text: reply }]);
      await sidebar.getByRole("button", { name, exact: true }).click();
      await input.fill("Check the tracker");
      await input.press("Enter");
      await expect(page.getByText(reply)).toBeVisible({ timeout: 30_000 });
      await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
      return gateway.completions().at(-1)!;
    }
    const first = await ask("Nova", "Nova first.");
    expect(toolNames(first)).toEqual(expect.arrayContaining(["web_search", "web_fetch"]));
    expect(toolNames(first).some((name) => name.endsWith("create_issue"))).toBe(true);

    // Turning Web off for Nova removes it from Nova's next request, not Orin's.
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    await openBotSettings(page, "Tools");
    const tab = page.getByRole("region", { name: "Tool groups" });
    await expect(page.getByTestId("tool-budget")).toContainText("Its last message listed");
    await tab.getByRole("switch", { name: "Web" }).uncheck();
    await expect(tab.getByRole("switch", { name: "Web" })).not.toBeChecked();
    const offWeb = await ask("Nova", "Nova without web.");
    expect(toolNames(offWeb)).not.toContain("web_search");
    expect(toolNames(offWeb)).not.toContain("web_fetch");
    expect(toolNames(offWeb)).toContain("read");
    expect(systemOf(offWeb)).toContain("turned off these tools for Nova: Web");
    const orin = await ask("Orin", "Orin with web.");
    expect(toolNames(orin)).toContain("web_search");
    expect(systemOf(orin)).not.toContain("turned off these tools");

    // Excluding one of the app's tools removes it and keeps the app's other tools.
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    await openBotSettings(page, "Tools");
    await page.locator("summary", { hasText: "Tool selection" }).click();
    await page.getByRole("radio", { name: "Custom selection" }).check();
    await page.locator("summary", { hasText: "Edit as text" }).click();
    await page.getByRole("textbox", { name: "Exclude" }).fill(`mcp:${trackerId}:create_issue`);
    await page.getByRole("button", { name: "Save tool selection" }).click();
    await expect(page.getByText("Custom selection saved")).toBeVisible();
    // The list reads by app name; the internal server id stays in the text editor.
    await expect(page.locator(".tools-summary")).toContainText("Tracker: create issue");
    const excluded = await ask("Nova", "Nova without create.");
    expect(toolNames(excluded).some((name) => name.endsWith("create_issue"))).toBe(false);
    expect(toolNames(excluded).some((name) => name.endsWith("search_issues"))).toBe(true);

    // A bad selector is refused with its line, and nothing is saved.
    await sidebar.getByRole("button", { name: "Nova", exact: true }).click();
    await openBotSettings(page, "Tools");
    if (!await page.getByRole("textbox", { name: "Exclude" }).isVisible()) await page.locator("summary", { hasText: "Edit as text" }).click();
    await page.getByRole("textbox", { name: "Exclude" }).fill("native:we*");
    await page.getByRole("button", { name: "Save tool selection" }).click();
    await expect(page.getByRole("alert").filter({ hasText: "Exclude, line 1" })).toBeVisible();
    await page.getByRole("textbox", { name: "Exclude" }).fill(`mcp:${trackerId}:create_issue`);

    // The tool-call limit stops a scripted loop with a clear message.
    const limit = page.getByRole("spinbutton", { name: "Max tool calls" });
    await limit.fill("10");
    await limit.press("Enter");
    await expect.poll(() => page.evaluate(async () => (await window.desktop.crew.roster()).bots.find((bot) => bot.name === "Nova")!.extensions.tools)).toMatchObject({ maxToolCalls: 10 });
    await shots(app, page, "tools-tab");
    await shots(app, page, "tools-advanced", "bottom");
    const before = gateway.completions().length;
    const loop = Array.from({ length: 14 }, () => ({ calls: [{ name: "todo_write", arguments: { todos: [{ content: "Loop", status: "in_progress" }] } }] }));
    gateway.script([...loop, { text: "never" }]);
    await input.fill("Loop forever");
    await input.press("Enter");
    // Updating its own plan never asks for approval.
    await expect(page.getByText("Stopped after 10 tool calls", { exact: false })).toBeVisible({ timeout: 60_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);
    expect(gateway.completions().length - before).toBeLessThanOrEqual(11);
    await expect(page.getByText("never", { exact: true })).toHaveCount(0);

    // Settings: one Show tool steps switch, on the Chat page.
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));
    await page.getByRole("dialog", { name: "Settings" }).getByRole("tab", { name: "Chat", exact: true }).click();
    await expect(page.getByRole("switch", { name: "Show tool steps" })).toBeChecked();
    await shots(app, page, "tool-calls-setting");
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await server.close(); await rm(root, { recursive: true, force: true });
  }
});
