// Throwaway critic tour library. Not for commit.
import { _electron as electron, expect, type ElectronApplication, type Page } from "@playwright/test";
import { appendFile, mkdir, mkdtemp, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { startFakeGateway, type FakeGateway } from "../../src/testing/fake-gateway.js";
import { encryptTestCredentials, holdTestCredentials, installTestEncryption } from "./credentials.js";

export const OUT = "/Users/silen/.explabs-ops/desktop-ui/critic/round1/shots";
export const LOG = "/Users/silen/.explabs-ops/desktop-ui/critic/round1/shots.jsonl";
export const MODELS = ["experiential-large", "experiential-small", "experiential-medium", "gpt-6-sol", "claude-fable-5.1", "gemini-3.8-flash"].map((id) => ({ id, object: "model", created: 0, owned_by: "exp" }));
const lane = (p: string, i: number, o: number) => ({ id: "l-" + p, provider: p, billing_source: "host_managed", input_nano_usd_per_million: i, output_nano_usd_per_million: o });
const entry = (slug: string, display_name: string, ctx: number, p = "openai", i = 2_000_000_000, o = 8_000_000_000) =>
  ({ model: { slug, display_name, context_window: ctx }, providers: [lane(p, i, o)], default_provider_ids: ["l-" + p] });
export const CATALOG = { total: 4, models: [
  entry("gpt-6-sol", "GPT-6 Sol", 400000),
  entry("claude-fable-5.1", "Claude Fable 5.1", 1000000, "anthropic", 3_000_000_000, 15_000_000_000),
  entry("gemini-3.8-flash", "Gemini 3.8 Flash", 1000000, "google", 300_000_000, 1_200_000_000),
  entry("deepseek-v4-flash", "DeepSeek V4 Flash", 128000, "novita", 200_000_000, 800_000_000),
] };
export const ALIASES = { aliases: [
  { name: "experiential-large", target_model_slug: "gpt-6-sol", active: true, default_role: "large" },
  { name: "experiential-small", target_model_slug: "gemini-3.8-flash", active: true, default_role: "small" },
  { name: "experiential-medium", target_model_slug: "claude-fable-5.1", active: true, default_role: "medium" },
] };
export const CREDITS = { data: { total_credits: 50, total_usage: 12.34, plan: { allowance: { today: { used_credits: 140, limit_credits: 500 } } } } };

let counter = 0;
export function setCounter(n: number) { counter = n; }

export async function gatewayUp(): Promise<FakeGateway> {
  const gateway = await startFakeGateway([], MODELS);
  gateway.setRead("/api/models", CATALOG); gateway.setRead("/api/aliases", ALIASES); gateway.setRead("/api/v1/credits", CREDITS);
  return gateway;
}

export async function launch(variant: "crew" | "classic", root: string, gateway: FakeGateway, extraEnv: Record<string, string> = {}): Promise<{ app: ElectronApplication; page: Page }> {
  const saved = await holdTestCredentials(root);
  const app = await electron.launch({ chromiumSandbox: true, args: [resolve("."), "--use-mock-keychain"],
    env: { PATH: process.env.PATH ?? "/usr/bin:/bin", ...(process.env.CRIT_HEADLESS ? { EXP_CODE_DESKTOP_HEADLESS: "1" } : {}), HOME: root, TMPDIR: tmpdir(),
      EXP_CODE_HOME: join(root, "config"), EXP_CODE_DESKTOP_DATA: join(root, "app"), EXP_CODE_DESKTOP_GATEWAY_URL: gateway.baseUrl,
      EXP_CODE_DESKTOP_VARIANT: variant, EXP_CODE_DESKTOP_ONBOARDING: "off", EXP_CODE_DESKTOP_TOUR: "off", EXP_CODE_DESKTOP_COMPUTER: "stub", ...extraEnv } });
  await installTestEncryption(app, root, saved ?? encryptTestCredentials({ hostedKey: "xpl_crit_only", baseUrl: gateway.baseUrl, savedAt: new Date().toISOString(), keyName: "crit", accountEmail: "silen@experientiallabs.ai" } as never));
  const page = await app.firstWindow();
  page.setDefaultTimeout(7000);
  await size(app, 1440, 900);
  await page.getByRole("button", { name: "Refresh connection", exact: true }).first().click().catch(() => {});
  await page.waitForTimeout(1200);
  return { app, page };
}

export async function size(app: ElectronApplication, w: number, h: number) {
  await app.evaluate(({ BrowserWindow }, [w, h]) => { const win = BrowserWindow.getAllWindows()[0]!; win.setContentSize(w, h); }, [w, h]);
}

/** Captures the current state in light and dark (and narrow when asked). */
export async function shot(page: Page, app: ElectronApplication, name: string, note: string, opts: { narrow?: boolean; full?: boolean } = {}) {
  counter += 1;
  const id = String(counter).padStart(3, "0");
  const files: string[] = [];
  await page.waitForTimeout(350);
  for (const theme of ["light", "dark"] as const) {
    await page.emulateMedia({ colorScheme: theme });
    await page.waitForTimeout(200);
    const f = `${id}-${name}-${theme}.png`; await page.screenshot({ path: join(OUT, f), fullPage: opts.full }); files.push(f);
  }
  if (opts.narrow) {
    await size(app, 820, 900); await page.waitForTimeout(500);
    for (const theme of ["light", "dark"] as const) {
      await page.emulateMedia({ colorScheme: theme }); await page.waitForTimeout(200);
      const f = `${id}-${name}-${theme}-820.png`; await page.screenshot({ path: join(OUT, f) }); files.push(f);
    }
    await size(app, 1440, 900); await page.waitForTimeout(400);
  }
  await page.emulateMedia({ colorScheme: "light" });
  await appendFile(LOG, JSON.stringify({ id, name, note, files }) + "\n");
}

/** Runs a step; a failure is logged, never fatal. */
export async function step(label: string, run: () => Promise<unknown>) {
  try { await run(); }
  catch (error) { console.log(`STEP FAILED ${label}: ${(error as Error).message.split("\n")[0]}`); await appendFile(LOG, JSON.stringify({ failed: label, error: (error as Error).message.split("\n")[0] }) + "\n"); }
}

export async function esc(page: Page, n = 2) { for (let i = 0; i < n; i++) { await page.keyboard.press("Escape").catch(() => {}); await page.waitForTimeout(120); } }

export async function freshRoot(): Promise<string> {
  const root = await mkdtemp(join(tmpdir(), "exp-crit-"));
  await mkdir(OUT, { recursive: true });
  return root;
}

export const nav = (page: Page) => page.getByRole("navigation", { name: "Crew" });
export const box = (page: Page) => page.getByRole("textbox", { name: "Message" });
export async function say(page: Page, text: string) { await box(page).fill(text); await box(page).press("Enter"); }
export async function openChat(page: Page, name: string) { const b = nav(page).getByRole("button", { name, exact: true }); if (await b.count()) await b.first().click(); else await nav(page).getByRole("button", { name: new RegExp("^" + name) }).first().click(); await page.waitForTimeout(500); }
export async function idle(page: Page) { await expect(page.getByRole("button", { name: "Stop", exact: true })).toHaveCount(0, { timeout: 30_000 }); }
export async function allow(page: Page) { const r = page.getByRole("region", { name: "Tool approval" }); await r.waitFor({ timeout: 20000 }); await r.getByRole("button", { name: /Allow for this chat|Allow once|Allow/ }).first().click(); }

/** Starter crew plus three more bots and a second channel, each bot on its own model. */
export async function seedCrew(page: Page) {
  await page.getByRole("button", { name: "Create this crew" }).click();
  await expect(nav(page).getByRole("button", { name: "Launch team", exact: true })).toBeVisible();
  await page.evaluate(async () => {
    const c = window.desktop.crew;
    const roster = await c.roster();
    const models: Record<string, string> = { Nova: "experiential-large", Orin: "experiential-small", Wren: "experiential-medium" };
    for (const bot of roster.bots) await c.saveBot(bot.id, { name: bot.name, role: bot.role, personality: bot.personality, model: models[bot.name]!, color: bot.color });
    const ada = await c.saveBot(null, { name: "Ada", role: "Analyst", personality: "You turn data into short, clear answers with numbers.", model: "gpt-6-sol", color: roster.bots[0]!.color });
    const bo = await c.saveBot(null, { name: "Bo", role: "Designer", personality: "You review layouts and suggest small, concrete changes.", model: "claude-fable-5.1", color: roster.bots[1]!.color });
    await c.saveBot(null, { name: "Quinn", role: "Support", personality: "You answer customer questions kindly and briefly.", model: "experiential-small", color: roster.bots[2]!.color });
    const wren = roster.bots.find((b) => b.name === "Wren")!;
    await c.saveChannel(null, { name: "Design review", leadId: bo.id, memberIds: [bo.id, wren.id, ada.id] });
  });
  await page.reload(); await page.waitForTimeout(1500);
}

export async function writeNote(path: string, text: string) { await writeFile(path, text); }

/** Approves any waiting tool approval until the bot is idle. */
export async function settle(page: Page, ms = 30000) {
  const end = Date.now() + ms;
  await page.waitForTimeout(1500);
  while (Date.now() < end) {
    const r = page.getByRole("region", { name: "Tool approval" });
    if (await r.count()) { await r.getByRole("button", { name: /Allow for this chat|Allow once|^Allow/ }).first().click().catch(() => {}); }
    if (!(await page.getByRole("button", { name: "Stop", exact: true }).count()) && !(await r.count())) return;
    await page.waitForTimeout(400);
  }
}
/** Rapid frames right after an action, to see transitions and layout shift. */
export async function burst(page: Page, name: string, action: () => Promise<unknown>, times = [0, 50, 120, 250, 500]) {
  const { join } = await import("node:path");
  const start = Date.now(); const p = action(); const files: string[] = [];
  for (const t of times) { const wait = t - (Date.now() - start); if (wait > 0) await page.waitForTimeout(wait); const f = `burst-${name}-${t}ms.png`; await page.screenshot({ path: join(OUT, f) }); files.push(f); }
  await p.catch(() => {});
  await appendFile(LOG, JSON.stringify({ id: "burst", name, files }) + "\n");
}
