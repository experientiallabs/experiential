// Throwaway critic tour, part B: panels, bot/channel settings, workspace, app settings. Not for commit.
import { test, expect, type Page, type ElectronApplication } from "@playwright/test";
import { allow, esc, settle, freshRoot, gatewayUp, idle, launch, nav, openChat, say, seedCrew, setCounter, shot, step } from "./zz-crit-lib.js";

async function panelTabs(page: Page, app: ElectronApplication, who: string) {
  const tabs = page.locator(".crew-bp-tabs [role=tab]:visible");
  const names = (await tabs.allInnerTexts()).map((t) => t.trim()).filter(Boolean);
  for (const name of names) await step(`${who}-tab-${name}`, async () => { await page.locator(".crew-bp-tabs").getByRole("tab", { name, exact: true }).first().click(); await shot(page, app, `${who}-panel-${name.toLowerCase().replace(/\W+/g, "-")}`, `${who} right panel, ${name} tab`); });
  await step(`${who}-more-tabs`, async () => {
    const more = page.locator(".crew-bp-tabs .ui-tabs > .ui-tab-more:not([tabindex='-1'])");
    if (await more.count()) { await more.first().click(); await shot(page, app, `${who}-panel-tabs-more`, `${who} panel tab overflow menu`); await esc(page, 1); }
  });
  await step(`${who}-corner-more`, async () => { await page.locator(".crew-bp-corner").getByRole("button", { name: "More", exact: true }).click(); await shot(page, app, `${who}-panel-more-menu`, `${who} panel ... menu`); await esc(page, 1); });
}

async function settingsSections(page: Page, app: ElectronApplication, who: string) {
  await page.locator(".crew-bp-corner").getByRole("button", { name: "Settings", exact: true }).click();
  await page.locator("aside.crew-settings").waitFor();
  await shot(page, app, `${who}-settings-top`, `${who} settings panel, top`, { narrow: true });
  const labels = await page.locator("aside.crew-settings section.crew-settings-section").evaluateAll((s) => s.map((e) => e.getAttribute("aria-label") ?? ""));
  for (const label of labels) await step(`${who}-section-${label}`, async () => {
    const region = page.locator("aside.crew-settings").getByRole("region", { name: label, exact: true });
    const header = region.locator("[data-section-header]").first();
    if (await header.count() && await header.getAttribute("aria-expanded") !== "true") await header.click();
    await region.scrollIntoViewIfNeeded(); await header.evaluate((e) => e.scrollIntoView({ block: "start" })).catch(() => {});
    await shot(page, app, `${who}-settings-${label.toLowerCase().replace(/\W+/g, "-")}`, `${who} settings: ${label} section`);
    if (await header.count() && await header.getAttribute("aria-expanded") === "true") await header.click().catch(() => {});
  });
  await step(`${who}-settings-search`, async () => { await page.locator("aside.crew-settings").getByRole("combobox").fill("model"); await shot(page, app, `${who}-settings-search`, `${who} settings search 'model'`); await page.locator("aside.crew-settings").getByRole("combobox").fill(""); });
  await page.locator("aside.crew-settings .crew-settings-back").click().catch(() => {});
}

test("B", async () => {
  test.setTimeout(1_500_000);
  setCounter(Number(process.env.CRIT_START ?? "100"));
  const root = await freshRoot();
  const gateway = await gatewayUp();
  const { app, page } = await launch("crew", root, gateway);
  try {
    await seedCrew(page);
    // Content: files, board, memory, automation, department, skill, connector.
    await step("seed-content", async () => {
      await page.evaluate(async () => {
        const c = window.desktop.crew; const r = await c.roster(); const nova = r.bots.find((b) => b.name === "Nova")!; const orin = r.bots.find((b) => b.name === "Orin")!;
        await c.invoke("files", "uploadBytes", "", "budget.csv", new TextEncoder().encode("region,units\nEU,120\nUS,340\nAPAC,90\n"));
        await c.invoke("files", "uploadBytes", "", "launch-notes.md", new TextEncoder().encode("# Launch notes\n\nShip on Jan 12.\n"));
        await c.invoke("memory", "add", { kind: "bot", id: orin.id }, "Orin cites sources inline");
        await c.invoke("memory", "add", { kind: "bot", id: nova.id }, "Silen prefers short answers with a table");
        await c.invoke("automations", "save", null, { name: "Daily brief", instructions: "Brief me on yesterday's work.", chat: { kind: "bot", id: nova.id }, schedule: { kind: "daily", time: "09:00" }, timeZone: "UTC" });
        await c.invoke("automations", "save", null, { name: "Weekly report", instructions: "Write the weekly status report.", chat: { kind: "bot", id: orin.id }, schedule: { kind: "weekly", days: [1], time: "16:00" }, timeZone: "UTC" });
        await c.invoke("departments", "create", "Research", [orin.id]);
        await c.invoke("skills", "create", "library", { name: "release-notes", description: "Write release notes from merged work.", instructions: "List merged PRs. Group by area. Three bullets each." });
      });
      await page.evaluate((url) => window.desktop.addConnector("Tracker", url), gateway.origin + "/mcp").catch(() => {});
      await openChat(page, "Nova");
      gateway.script([{ calls: [{ name: "board_add_card", arguments: { title: "Write the launch post", detail: "Two paragraphs." } }] }, { calls: [{ name: "board_add_card", arguments: { title: "Fix onboarding copy", detail: "Shorter first screen." } }] }, { calls: [{ name: "write", arguments: { path: "plan.md", content: "# Plan\n" } }] }, { text: "Two cards on the board and plan.md written." }]);
      await say(page, "Set up the board and write plan.md");
      await settle(page);
      await openChat(page, "Wren"); gateway.script([{ status: 400, error: "The model rejected this request." }]); await say(page, "Write the announcement"); await page.waitForTimeout(2500);
      // Pending outbound approval: a connector tool call waiting.
      await openChat(page, "Orin"); gateway.script([{ calls: [{ name: "write", arguments: { path: "notes.md", content: "notes" } }] }, { text: "ok" }]); await say(page, "Write notes.md"); await page.getByRole("region", { name: "Tool approval" }).waitFor({ timeout: 15000 });
    });
    // Bot panel and settings.
    await step("nova-open", () => openChat(page, "Nova"));
    await panelTabs(page, app, "bot");
    await step("bot-settings", () => settingsSections(page, app, "bot"));
    // Channel panel and settings.
    await step("ch-open", () => openChat(page, "Launch team"));
    await panelTabs(page, app, "channel");
    await step("channel-settings", () => settingsSections(page, app, "channel"));
    await step("channel-threads", async () => { await page.getByRole("button", { name: "Threads", exact: true }).first().click(); await shot(page, app, "channel-threads", "Channel Threads (feed) view"); await esc(page, 1); });
    await step("channel-header-menu", async () => { await page.getByRole("button", { name: "Launch team menu" }).click(); await shot(page, app, "channel-header-menu", "Channel header (title) menu"); await esc(page, 1); });
    await step("member-chip", async () => { await page.getByRole("button", { name: "Orin. Open settings" }).click(); await shot(page, app, "channel-member-click", "Click a member avatar in channel header"); await esc(page, 1); });
    await step("hide-panel", async () => { await page.getByRole("button", { name: "Hide workspace" }).click(); await shot(page, app, "channel-panel-hidden", "Channel with right panel hidden"); await page.getByRole("button", { name: /Show workspace/ }).click().catch(() => {}); });

    // Workspace and its pages.
    const pages = ["Board", "Problems to look at", "Automations", "Saved workflows", "Files", "Meeting notes", "Skill Finder", "Templates", "Apps", "Plugins"];
    await step("workspace", async () => { await nav(page).getByRole("button", { name: "Workspace", exact: true }).click(); await shot(page, app, "workspace", "Workspace index", { narrow: true }); });
    for (const name of pages) await step(`ws-${name}`, async () => {
      await nav(page).getByRole("button", { name: "Workspace", exact: true }).click();
      await page.getByRole("region", { name: "Workspace" }).getByRole("button", { name, exact: true }).click();
      await page.waitForTimeout(700);
      await shot(page, app, `ws-${name.toLowerCase().replace(/\W+/g, "-")}`, `Workspace: ${name}`, { narrow: name === "Board" || name === "Automations" || name === "Files" });
      if (name === "Automations") {
        await step("auto-calendar", async () => { await page.getByRole("button", { name: /Calendar/ }).or(page.getByRole("tab", { name: /Calendar/ })).first().click(); await shot(page, app, "ws-automations-calendar", "Automations calendar view"); });
        await step("auto-new", async () => { await page.getByRole("button", { name: /^New automation|^New$/ }).first().click(); await shot(page, app, "ws-automations-new", "New automation form"); await esc(page, 2); });
      }
      if (name === "Board") await step("board-card", async () => { await page.getByRole("region", { name: "Board", exact: true }).getByRole("button", { name: "Write the launch post", exact: true }).click(); await shot(page, app, "ws-board-card", "Board card detail"); await esc(page, 1); });
      if (name === "Files") await step("files-preview", async () => { await page.getByText("budget.csv").first().click(); await shot(page, app, "ws-files-preview", "File preview (csv)"); });
      await esc(page, 2);
    });

    // App settings.
    await step("app-settings", async () => { await app.evaluate(({ Menu }) => Menu.getApplicationMenu()!.getMenuItemById("settings")!.click()); await page.getByRole("dialog", { name: "Settings" }).waitFor(); });
    const tabs = await page.getByRole("dialog", { name: "Settings" }).getByRole("tab").allInnerTexts().catch(() => [] as string[]);
    for (const tab of tabs.map((x) => x.trim()).filter(Boolean)) await step(`settings-${tab}`, async () => {
      const dlg = page.getByRole("dialog", { name: "Settings" });
      await dlg.getByRole("tab", { name: tab, exact: true }).click(); await page.waitForTimeout(400);
      await dlg.locator(".settings-content").evaluate((e) => e.scrollTo(0, 0));
      await shot(page, app, `settings-${tab.toLowerCase().replace(/\W+/g, "-")}`, `App Settings: ${tab}`, { narrow: tab === "General" || tab === "Connectors" });
      const h = await dlg.locator(".settings-content").evaluate((e) => [e.scrollHeight, e.clientHeight]);
      let y = h[1]!; let k = 2;
      while (y < h[0]! && k < 6) { await dlg.locator(".settings-content").evaluate((e, y) => e.scrollTo(0, y), y - 60); await shot(page, app, `settings-${tab.toLowerCase().replace(/\W+/g, "-")}-p${k}`, `App Settings: ${tab} (scrolled ${k})`); y += h[1]! - 60; k++; }
    });
    await step("settings-search", async () => { const dlg = page.getByRole("dialog", { name: "Settings" }); await dlg.getByRole("searchbox").fill("theme"); await shot(page, app, "settings-search", "App Settings search 'theme'"); await dlg.getByRole("searchbox").fill(""); });
    await step("connectors-directory", async () => {
      const dlg = page.getByRole("dialog", { name: "Settings" }); await dlg.getByRole("tab", { name: "Connectors", exact: true }).click();
      await dlg.getByRole("button", { name: /Browse|Add connector|Add an app|Directory|Add/ }).first().click(); await page.waitForTimeout(600);
      await shot(page, app, "settings-connectors-directory", "Connectors directory");
    });
    await esc(page, 3);
    await step("account-menu", async () => { await page.locator(".account-trigger").click(); await shot(page, app, "account-menu", "Account menu"); await esc(page, 1); });
  } finally {
    await app.close().catch(() => {}); await gateway.close();
  }
});
