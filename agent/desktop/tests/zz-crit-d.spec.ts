// Throwaway critic tour, part D: connectors, outbound approval, requests, computer, browser, voice. Not for commit.
import { test, type Page } from "@playwright/test";
import { createServer, type IncomingMessage } from "node:http";
import { esc, freshRoot, gatewayUp, launch, nav, openChat, say, seedCrew, setCounter, settle, shot, step } from "./zz-crit-lib.js";

async function mcp(): Promise<{ url: string; close(): void }> {
  const body = async (r: IncomingMessage) => { let t = ""; for await (const c of r) t += c; return t; };
  const server = createServer(async (req, res) => {
    if (req.method === "DELETE") { res.writeHead(204).end(); return; }
    if (req.method !== "POST") { res.writeHead(405).end(); return; }
    const rpc = JSON.parse(await body(req)) as { id?: number; method: string; params: { protocolVersion?: string } };
    if (rpc.id === undefined) { res.writeHead(202).end(); return; }
    const result = rpc.method === "initialize" ? { protocolVersion: rpc.params.protocolVersion, capabilities: { tools: {} }, serverInfo: { name: "slack", version: "1" } }
      : rpc.method === "tools/list" ? { tools: [
        { name: "search_messages", description: "Search messages", inputSchema: { type: "object", properties: { q: { type: "string" } } }, annotations: { readOnlyHint: true } },
        { name: "send_message", description: "Send a message to a channel", inputSchema: { type: "object", properties: { channel: { type: "string" }, text: { type: "string" } } } },
      ] } : { content: [{ type: "text", text: "sent" }] };
    res.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ jsonrpc: "2.0", id: rpc.id, result }));
  });
  await new Promise<void>((d) => server.listen(0, "127.0.0.1", d));
  return { url: `http://127.0.0.1:${(server.address() as { port: number }).port}/mcp`, close: () => { server.closeAllConnections(); server.close(); } };
}

async function waitApproval(page: Page) { await page.getByRole("region", { name: "Tool approval" }).waitFor({ timeout: 20000 }); }

test("D", async () => {
  test.setTimeout(900_000);
  setCounter(Number(process.env.CRIT_START ?? "300"));
  const root = await freshRoot();
  const gateway = await gatewayUp();
  const server = await mcp();
  const { app, page } = await launch("crew", root, gateway);
  try {
    await seedCrew(page);
    await step("connector-add", async () => {
      await page.evaluate(async (url) => { await window.desktop.addConnector("Team Chat", url); const row = (await window.desktop.connectors()).find((r) => r.name === "Team Chat")!; const nova = (await window.desktop.crew.roster()).bots.find((b) => b.name === "Nova")!; await window.desktop.crew.setConnectors(nova.id, [row.id]); }, server.url);
    });
    await step("outbound", async () => {
      await openChat(page, "Nova");
      gateway.script([{ text: "Ready." }]); await say(page, "hi"); await settle(page);
      const tools = (gateway.completions().at(-1)!.tools as { function: { name: string } }[]).map((t) => t.function.name);
      const send = tools.find((n) => n.endsWith("send_message")) ?? "send_message";
      gateway.script([{ calls: [{ name: send, arguments: { channel: "#launch", text: "Beta ships Friday. Notes in plan.md." } }] }, { text: "Posted to #launch." }]);
      await say(page, "Tell #launch the beta ships Friday"); await waitApproval(page);
      await shot(page, app, "approval-connector-outbound", "Connector outbound approval (send_message)", { narrow: true });
      await settle(page);
    });
    await step("request-connector", async () => {
      gateway.script([{ calls: [{ name: "request_connector", arguments: { app: "Linear", reason: "I need Linear to file the bug." } }] }, { text: "Waiting for Linear." }]);
      await say(page, "File the onboarding bug"); await page.waitForTimeout(4000); await settle(page, 6000).catch(() => {});
      await shot(page, app, "card-request-connector", "Bot asks to connect an app");
    });
    await step("request-credential", async () => {
      gateway.script([{ calls: [{ name: "request_credential", arguments: { credential_id: "docs_key", label: "Docs API key", reason: "The Docs server needs a key.", placeholder: "dk_..." } }] }, { text: "Thanks." }]);
      await say(page, "Connect the docs server"); await page.waitForTimeout(4000);
      await shot(page, app, "card-request-credential", "Bot asks for a secret");
      await esc(page, 1); await settle(page, 5000).catch(() => {});
    });
    await step("hand-off", async () => {
      await openChat(page, "Orin");
      gateway.script([{ calls: [{ name: "request_hand_off", arguments: { kind: "check", reason: "Solve the picture check on the sign-in page" } }] }, { text: "Thanks, continuing." }]);
      await say(page, "Sign in to the vendor portal"); await page.waitForTimeout(4000);
      await shot(page, app, "card-hand-off-request", "Bot asks you to take over (hand-off)");
      await settle(page, 5000).catch(() => {});
    });
    await step("goals", async () => {
      await openChat(page, "Wren");
      gateway.script([{ calls: [{ name: "todo_write", arguments: { todos: [{ content: "Outline the post", status: "completed" }, { content: "Write the draft", status: "in_progress" }, { content: "Edit for length", status: "pending" }] } }] }, { text: "Draft is underway.", delayMs: 6000 }]);
      await say(page, "Write the launch post"); await page.waitForTimeout(2500);
      await shot(page, app, "running-todos", "Running turn with a todo list", { narrow: true });
      await settle(page);
    });
    await step("data-chart", async () => {
      await openChat(page, "Ada");
      await page.evaluate(() => window.desktop.crew.invoke("files", "uploadBytes", "", "sales.csv", new TextEncoder().encode("region,units\nEU,120\nUS,340\nAPAC,90\n")));
      gateway.script([{ calls: [{ name: "data_load", arguments: { source: "sales.csv", folder: "team" } }] }, { calls: [{ name: "data_sql", arguments: { sql: "SELECT region, sum(units) AS units FROM sales GROUP BY region ORDER BY region" } }] },
        { calls: [{ name: "data_show", arguments: { table: "result_1", title: "Units by region", chart: { type: "bar", x: "region", y: "units" } } }] }, { text: "US leads with 340 units." }]);
      await say(page, "Chart units by region from sales.csv"); await settle(page, 40000);
      await shot(page, app, "card-data-chart", "Data load / SQL / chart cards");
    });
    await step("widget", async () => {
      gateway.script([{ calls: [{ name: "show_widget", arguments: { title: "Counter", html: "<p id='v'>Count 0</p><script>document.getElementById('v').textContent = 'Count ' + (1 + 2);</script>" } }] }, { text: "Here's the counter." }]);
      await say(page, "Show a counter widget"); await settle(page);
      await shot(page, app, "card-widget", "Widget card");
    });
    await step("skill-propose", async () => {
      gateway.script([{ calls: [{ name: "skill_propose", arguments: { name: "weekly-report", description: "Write the weekly status report.", instructions: "1. Gather the week's merged work.\n2. Write three bullets." } }] }, { text: "I proposed a skill." }]);
      await say(page, "Make this a skill"); await settle(page);
      await shot(page, app, "card-skill-proposal", "Skill proposal card");
    });
    await step("trigger", async () => {
      gateway.script([{ calls: [{ name: "trigger", arguments: { action: "create", name: "Stretch", instructions: "Remind me to stretch.", schedule: { kind: "once", in_minutes: 2 } } }] }, { text: "Reminder set." }]);
      await say(page, "Remind me to stretch in 2 minutes"); await settle(page);
      await shot(page, app, "card-automation-created", "Automation (trigger) created card");
    });
    // Computer.
    await step("screen", async () => {
      await openChat(page, "Nova");
      await page.locator(".crew-bp-corner").getByRole("button", { name: "Settings", exact: true }).click();
      const region = page.locator("aside.crew-settings").getByRole("region", { name: "Screen", exact: true });
      const header = region.locator("[data-section-header]"); if (await header.getAttribute("aria-expanded") !== "true") await header.click();
      await shot(page, app, "bot-settings-screen-off", "Screen settings before turning on");
      await page.getByRole("button", { name: /^Where Nova works:/ }).click(); await shot(page, app, "screen-where-menu", "Where Nova works menu");
      await page.getByRole("menuitemcheckbox", { name: /^This Mac/ }).click(); await page.waitForTimeout(400); await shot(page, app, "screen-turn-on", "Turn on computer use prompt");
      await page.getByRole("button", { name: "Turn on" }).click(); await page.waitForTimeout(800);
      await shot(page, app, "screen-tab", "Screen tab live (stub)", { narrow: true });
    });
    await step("screen-approval", async () => {
      gateway.script([{ calls: [{ name: "computer_screenshot", arguments: {} }] }, { calls: [{ name: "computer_click", arguments: { x: 100, y: 50, target: "Archive button" } }] }, { text: "Archived." }]);
      await say(page, "Archive the top email"); await waitApproval(page);
      await shot(page, app, "approval-screen", "Approval: see your screen");
      await settle(page, 30000);
      await shot(page, app, "screen-after", "After computer actions: transcript + Screen tab");
    });
    await step("browser-tab", async () => {
      const tab = page.locator(".crew-bp-tabs").getByRole("tab", { name: "Browser", exact: true });
      if (await tab.count()) await tab.click(); else { await page.locator(".crew-bp-corner").getByRole("button", { name: "Settings", exact: true }).click().catch(() => {}); const r = page.locator("aside.crew-settings").getByRole("region", { name: "Browser", exact: true }); await r.locator("[data-section-header]").click(); }
      await page.waitForTimeout(600); await shot(page, app, "browser-tab", "Browser tab / settings (stub)");
    });
    // Voice.
    await step("voice-call", async () => {
      await page.locator("aside.crew-settings .crew-settings-back").click().catch(() => {});
      await page.getByRole("button", { name: "Call Nova" }).click(); await page.waitForTimeout(1500);
      await shot(page, app, "voice-call", "Call with Nova (no mic in test)", { narrow: true });
      await page.getByRole("button", { name: /End call|Hang up|Leave/ }).first().click().catch(() => {}); await esc(page, 2);
    });
    await step("dictation", async () => {
      await page.getByRole("button", { name: "Add", exact: true }).first().click(); await page.getByRole("menuitem", { name: /dictation/i }).first().click(); await page.waitForTimeout(1200);
      await shot(page, app, "voice-dictation", "Dictation started"); await esc(page, 2);
    });
    await step("report-review", async () => {
      await page.getByRole("button", { name: "Add", exact: true }).first().click(); await page.getByRole("menuitem", { name: /Review security reports/ }).click().catch(() => {}); await page.waitForTimeout(1200);
      await shot(page, app, "report-review", "Review security reports entry"); await esc(page, 2);
    });
    await step("inbox-full", async () => { await nav(page).getByRole("button", { name: /^Inbox/ }).click(); await page.waitForTimeout(600); await shot(page, app, "inbox-populated", "Inbox with approvals and failures", { narrow: true }); });
  } finally {
    await app.close().catch(() => {}); await gateway.close(); server.close();
  }
});
