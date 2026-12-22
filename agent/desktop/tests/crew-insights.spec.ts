import { _electron as electron, expect, test, type ElectronApplication, type Page } from "@playwright/test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

const MODELS = ["experiential-large", "experiential-small"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));

async function launch(root: string, gateway: FakeGateway, env: Record<string, string> = {}): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"], env: {
    PATH: process.env.PATH ?? "/usr/bin:/bin", EXP_CODE_DESKTOP_HEADLESS: "1", HOME: root, TMPDIR: tmpdir(),
    ...(process.env.DISPLAY ? { DISPLAY: process.env.DISPLAY } : {}), ...(process.env.XAUTHORITY ? { XAUTHORITY: process.env.XAUTHORITY } : {}),
    EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
    EXP_CODE_DESKTOP_VARIANT: "crew", EXP_CODE_DESKTOP_NOTIFICATIONS: "record", EXP_CODE_DESKTOP_ONBOARDING: "off", ...env,
  } });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crew_test_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "test" }));
  const page = await app.firstWindow();
  await page.getByRole("button", { name: "Refresh connection", exact: true }).click();
  return { app, page };
}
const openSettings = (app: ElectronApplication) => app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]!.webContents.send("desktop:event", { type: "open-settings" }));

test("Crew insights: a run's trace with a teammate lane, the Insights page, the chat's usage, a limit card and the storage notice", async ({}, testInfo) => {
  const root = await mkdtemp(join(tmpdir(), "exp-desktop-crew-insights-"));
  const gateway = await startFakeGateway([], MODELS);
  // The plan reports a daily allowance, so the composer shows its ring.
  gateway.setRead("/api/v1/credits", { data: { total_credits: 5, total_usage: 3.8, plan: {
    tier: "free", free_core: null, org_wide: [{ window: "day", used_tokens: 840, limit_tokens: 1000 }], included_models: [], allowance: null } } });
  let app: ElectronApplication | undefined;
  try {
    // The disk reports 1 GB free, below the 2 GB line, so the storage notice shows.
    ({ app } = await launch(root, gateway, { EXP_CODE_DESKTOP_STORAGE_FREE_BYTES: String(1_000_000_000) }));
    const page = await app.firstWindow();
    const errors: string[] = []; page.on("pageerror", (error) => errors.push(error.message));
    await expect(page.getByRole("heading", { name: "Build your crew" })).toBeVisible();
    const ids = await page.evaluate(async () => {
      const ada = await window.desktop.crew.saveBot(null, { name: "Ada", role: "Lead", personality: "", model: "experiential-large", color: "green" });
      const orin = await window.desktop.crew.saveBot(null, { name: "Orin", role: "Researcher", personality: "", model: "experiential-small", color: "blue" });
      const team = await window.desktop.crew.saveChannel(null, { name: "Launch team", leadId: ada.id, memberIds: [ada.id, orin.id] });
      return { ada: ada.id, team: team.id };
    });
    await page.reload();

    const notice = page.getByRole("status", { name: "Disk almost full." });
    await expect(notice).toContainText("1 GB free");
    await page.screenshot({ path: testInfo.outputPath("insights-storage-light.png") });
    await notice.getByRole("button", { name: "Dismiss" }).click();
    await expect(notice).toHaveCount(0);

    // A channel run: the lead hands research to Orin, then answers; both cost credits.
    const sidebar = page.getByRole("navigation", { name: "Crew" });
    await sidebar.getByRole("button", { name: "Launch team", exact: true }).click();
    gateway.script([
      { calls: [{ name: "subagent", arguments: { tasks: [{ task: "Find three facts about the market.", agent: "orin" }] } }] },
      { text: "Orin's findings: the market is growing.", cost: 0.02 },
      { text: "The market is growing. I'll draft the plan.", cost: 0.03 },
    ]);
    const input = page.getByRole("textbox", { name: "Message" });
    await input.fill("Research the market"); await input.press("Enter");
    const review = page.getByRole("region", { name: "Tool approval" });
    await expect(review).toBeVisible({ timeout: 30_000 });
    await review.getByRole("button", { name: "Allow for this chat" }).click();
    await expect(page.getByText("I'll draft the plan.", { exact: false })).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0);

    // Credits show in one place: no header chip (the sidebar keeps the total, a reply's cost is on hover).
    await expect(page.getByRole("button", { name: /^Credits in this/ })).toHaveCount(0);
    // The ring beside the model name: 84% of today's allowance, amber.
    const ring = page.getByRole("meter", { name: "Daily plan usage: 84%" });
    await expect(ring).toHaveAttribute("data-state", "near");

    // Spending: the run opens as a trace with the lead's lane and Orin's.
    await openSettings(app);
    const settings = page.getByRole("dialog", { name: "Settings", exact: true });
    await settings.getByRole("tab", { name: "Usage", exact: true }).click();
    await settings.getByRole("button", { name: /^Open the trace of Ada's run/ }).first().click();
    const trace = page.getByRole("dialog", { name: "Run of Ada" });
    await expect(trace).toBeVisible();
    await expect(trace.getByRole("group", { name: "Ada's steps" })).toBeVisible();
    await expect(trace.getByRole("group", { name: "Orin's steps" })).toBeVisible();
    const teammate = trace.getByRole("group", { name: "Orin's steps" }).getByRole("button").first();
    await expect(teammate).toHaveAttribute("aria-label", /Teammate's work/);
    await trace.getByRole("group", { name: "Ada's steps" }).getByRole("button").first().focus();
    await page.keyboard.press("End");
    await expect(teammate).toBeFocused();
    await page.screenshot({ path: testInfo.outputPath("insights-trace-light.png") });
    await page.keyboard.press("Escape");
    await expect(trace).toHaveCount(0);

    // Insights: the last 30 days' credits from the ledger.
    await settings.getByRole("tab", { name: "Usage", exact: true }).click();
    // One stat row (Spending's) and one table (Recent runs) on the Usage page.
    await expect(settings.getByRole("group", { name: "Credits used in this period" })).toContainText("5");
    await expect(settings.getByRole("group", { name: "Last 30 days" })).toHaveCount(0);
    // Spending lists each bot; Insights does not repeat it (round 5 S38).
    await expect(settings.getByRole("region", { name: "Insights" }).getByRole("region", { name: "By bot" })).toHaveCount(0);
    // By model follows the Usage page's period; Insights does not repeat it.
    await expect(settings.getByRole("group", { name: "By model" })).toBeVisible();
    await expect(settings.getByRole("region", { name: "Insights" }).getByRole("region", { name: "By model" })).toHaveCount(0);
    await expect(settings.getByRole("region", { name: "Most expensive runs" })).toHaveCount(0);
    await page.screenshot({ path: testInfo.outputPath("insights-page-light.png") });
    await page.keyboard.press("Escape");

    // A plan limit: the gateway refuses with a 429 that names the daily allowance.
    await sidebar.getByRole("button", { name: "Ada", exact: true }).click();
    gateway.script([{ status: 429, error: "free_limit_reached: You used today's free allowance.", headers: { "retry-after": "10800" } }]);
    await input.fill("One more"); await input.press("Enter");
    const card = page.getByRole("status", { name: "Daily plan limit reached" });
    await expect(card).toBeVisible({ timeout: 30_000 });
    await expect(card).toContainText("84% of today's allowance used");
    await expect(card).toContainText("Resets");
    await card.getByRole("button", { name: "Try again" }).click();
    await expect(card).toContainText("You are under the limit now.");
    await page.screenshot({ path: testInfo.outputPath("insights-limit-light.png") });
    // A credit refusal while the account still has credits names the cap, never "Out of credits" beside a balance.
    gateway.script([{ status: 402, error: "Insufficient credits." }]);
    await input.fill("And another"); await input.press("Enter");
    const cap = page.getByRole("status", { name: "A spending limit was reached" });
    await expect(cap).toBeVisible({ timeout: 30_000 });
    await expect(cap).not.toContainText("Balance");
    expect(ids.ada).toBeTruthy();
    expect(errors).toEqual([]);
  } finally {
    await app?.close(); await gateway.close(); await rm(root, { recursive: true, force: true });
  }
});
